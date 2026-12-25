#[allow(dead_code)]
mod strategy;

use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};

use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use strategy::{TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::heuristic::{RolloutPolicy, select_card_with_policy};
use sueca_solver::neural::{
    MAX_SEQ_LEN, NeuralObservation, PlayHistory, canonical_card, canonical_mask, rel_seat,
};
use sueca_solver::pimc::{
    PimcObjective, select_best_move, solve_pimc_rollout_stats_serial_with_policy,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const MAGIC: &[u8; 8] = b"SUECADS1";
const VERSION: u32 = 1;
const HEADER_BYTES: u64 = 20;
const COUNT_OFFSET: u64 = 12;
const RECORD_BYTES: usize = 1 + 2 * MAX_SEQ_LEN + 9 + 4 + 3 + 40 + 4 * 8 + 2 * 40 * 4;
const POPULATION_WORLDS: usize = 16;

#[derive(Debug, PartialEq)]
pub(crate) struct Record {
    pub(crate) observation: NeuralObservation,
    best_card: u8,
    final_own_points: u8,
    final_win: u8,
    hidden_owner: [u8; 40],
    q_points: [f32; 40],
    q_win: [f32; 40],
}

impl Record {
    fn to_bytes(&self) -> [u8; RECORD_BYTES] {
        let o = &self.observation;
        let mut bytes = [0; RECORD_BYTES];
        let mut out = &mut bytes[..];
        out.write_all(&[o.seq_len as u8]).unwrap();
        out.write_all(&o.history_cards).unwrap();
        out.write_all(&o.history_seats).unwrap();
        out.write_all(&[
            o.current_trick_len,
            o.current_trick_winner_rel,
            o.trick_number,
            o.trick_points,
            o.own_score,
            o.opp_score,
            self.best_card,
            self.final_own_points,
            self.final_win,
        ])
        .unwrap();
        out.write_all(&o.voids_rel).unwrap();
        out.write_all(&o.current_trick_cards).unwrap();
        out.write_all(&self.hidden_owner).unwrap();
        for mask in [o.ego_hand, o.played_mask, o.legal_mask, o.unseen_mask] {
            out.write_all(&mask.to_le_bytes()).unwrap();
        }
        for value in self.q_points.into_iter().chain(self.q_win) {
            out.write_all(&value.to_le_bytes()).unwrap();
        }
        assert!(out.is_empty());
        bytes
    }

    #[allow(dead_code, reason = "used by neural_eval parity mode")]
    pub(crate) fn read_from(reader: &mut impl Read) -> io::Result<Self> {
        let bytes = read_array::<RECORD_BYTES>(reader)?;
        let mut input = bytes.as_slice();
        let [seq_len] = read_array(&mut input)?;
        let history_cards = read_array(&mut input)?;
        let history_seats = read_array(&mut input)?;
        let [
            current_trick_len,
            current_trick_winner_rel,
            trick_number,
            trick_points,
            own_score,
            opp_score,
            best_card,
            final_own_points,
            final_win,
        ] = read_array(&mut input)?;
        let voids_rel = read_array(&mut input)?;
        let current_trick_cards = read_array(&mut input)?;
        let hidden_owner = read_array(&mut input)?;
        let ego_hand = u64::from_le_bytes(read_array(&mut input)?);
        let played_mask = u64::from_le_bytes(read_array(&mut input)?);
        let legal_mask = u64::from_le_bytes(read_array(&mut input)?);
        let unseen_mask = u64::from_le_bytes(read_array(&mut input)?);
        let mut q_points = [0.0; 40];
        let mut q_win = [0.0; 40];
        for value in q_points.iter_mut().chain(&mut q_win) {
            *value = f32::from_le_bytes(read_array(&mut input)?);
        }
        assert!(input.is_empty());

        let seq_len = usize::from(seq_len);
        let trick_len = usize::from(current_trick_len);
        if seq_len > MAX_SEQ_LEN
            || trick_len > 3
            || current_trick_winner_rel > 4
            || history_cards[..seq_len].iter().any(|&card| card >= 40)
            || history_seats[..seq_len].iter().any(|&seat| seat >= 4)
            || current_trick_cards[..trick_len]
                .iter()
                .any(|&card| card >= 40)
            || (ego_hand | played_mask | legal_mask | unseen_mask) >> 40 != 0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid SUECADS1 observation",
            ));
        }

        Ok(Self {
            observation: NeuralObservation {
                seq_len,
                history_cards,
                history_seats,
                current_trick_len,
                current_trick_winner_rel,
                trick_number,
                trick_points,
                own_score,
                opp_score,
                voids_rel,
                current_trick_cards,
                ego_hand,
                played_mask,
                legal_mask,
                unseen_mask,
            },
            best_card,
            final_own_points,
            final_win,
            hidden_owner,
            q_points,
            q_win,
        })
    }
}

fn read_array<const N: usize>(reader: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn write_header(writer: &mut impl Write, count: u32) -> io::Result<()> {
    writer.write_all(MAGIC)?;
    writer.write_all(&VERSION.to_le_bytes())?;
    writer.write_all(&count.to_le_bytes())?;
    writer.write_all(&(RECORD_BYTES as u32).to_le_bytes())
}

#[allow(dead_code, reason = "used by neural_eval parity mode")]
pub(crate) fn read_header(reader: &mut impl Read, file_bytes: u64) -> io::Result<u32> {
    let magic = read_array::<8>(reader)?;
    let version = u32::from_le_bytes(read_array(reader)?);
    let count = u32::from_le_bytes(read_array(reader)?);
    let record_bytes = u32::from_le_bytes(read_array(reader)?);
    if magic != *MAGIC || version != VERSION || record_bytes as usize != RECORD_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected SUECADS1 v1 with 487-byte records",
        ));
    }
    if file_bytes != HEADER_BYTES + u64::from(count) * u64::from(record_bytes) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "SUECADS1 record count does not match file size",
        ));
    }
    Ok(count)
}

pub(crate) fn late_strict_win(game: &SuecaSimulatorGame) -> PimcObjective {
    if game.state.trick_number < 5 {
        PimcObjective::CardPoints
    } else {
        PimcObjective::StrictWin
    }
}

pub(crate) fn hidden_owners(game: &SuecaSimulatorGame) -> [u8; 40] {
    let mut owners = [0; 40];
    for seat in 0..4 {
        let relative = rel_seat(seat, game.state.current_player);
        if relative == 0 {
            continue;
        }
        let mut hand = canonical_mask(game.state.hands[seat as usize], game.state.trump);
        while hand != 0 {
            owners[hand.trailing_zeros() as usize] = relative;
            hand &= hand - 1;
        }
    }
    owners
}

fn population_card(game: &SuecaSimulatorGame, deal_idx: usize, seed: u64) -> u8 {
    let seat = game.state.current_player;
    let policy = if seat % 2 == 0 || deal_idx % 20 < 14 {
        RolloutPolicy::FeedAndLead
    } else if deal_idx % 20 < 17 {
        RolloutPolicy::HeuristicCurrent
    } else {
        return select_card_with_policy(game, seat, RolloutPolicy::FeedAndLead);
    };
    let stats = solve_pimc_rollout_stats_serial_with_policy(game, POPULATION_WORLDS, seed, policy);
    select_best_move(&stats, late_strict_win(game)).expect("population decision has a legal move")
}

fn label_decision(
    game: &SuecaSimulatorGame,
    history: &PlayHistory,
    final_own_points: u8,
    teacher_worlds: usize,
    seed: u64,
) -> Record {
    let stats = solve_pimc_rollout_stats_serial_with_policy(
        game,
        teacher_worlds,
        seed,
        RolloutPolicy::FeedAndLead,
    );
    let best =
        select_best_move(&stats, late_strict_win(game)).expect("teacher decision has a legal move");
    let trump = game.state.trump;
    let mut q_points = [0.0; 40];
    let mut q_win = [0.0; 40];
    for stat in stats {
        let card = canonical_card(stat.card, trump) as usize;
        q_points[card] = (stat.points_ev / 120.0) as f32;
        q_win[card] = stat.strict_win_prob as f32;
    }
    Record {
        observation: NeuralObservation::encode(game, history),
        best_card: canonical_card(best, trump),
        final_own_points,
        final_win: u8::from(final_own_points > TIE_POINTS),
        hidden_owner: hidden_owners(game),
        q_points,
        q_win,
    }
}

fn generate_deal(deal_idx: usize, seed: u64, samples: usize, teacher_worlds: usize) -> Vec<Record> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut game = random_deal(&mut rng);
    let mut history = PlayHistory::new();
    let mut decisions = Vec::new();
    while !game.state.is_terminal() {
        let legal = game.state.legal_moves();
        if game.state.trick_number < 9 && legal.count_ones() >= 2 {
            decisions.push((game, history));
        }
        let card = population_card(&game, deal_idx, rng.random());
        history.push(card, game.state.current_player);
        play_legal(&mut game, card);
    }

    decisions.shuffle(&mut rng);
    decisions.truncate(samples);
    decisions.sort_unstable_by_key(|(_, history)| history.len);
    decisions
        .iter()
        .map(|(decision, history)| {
            let outcome = team_points(&game.state, decision.state.current_player);
            label_decision(decision, history, outcome, teacher_worlds, rng.random())
        })
        .collect()
}

fn main() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage =
        "usage: neural_dataset <out_path> [deals] [samples_per_deal] [teacher_worlds] [seed]";
    let path = args.next().expect(usage);
    let mut parse = |default: u64| {
        args.next().map_or(default, |arg| {
            arg.to_str()
                .and_then(|value| value.parse().ok())
                .expect(usage)
        })
    };
    let deals = usize::try_from(parse(10_000)).expect(usage);
    let samples = usize::try_from(parse(4)).expect(usage);
    let teacher_worlds = usize::try_from(parse(64)).expect(usage);
    let seed = parse(812_345);
    assert!(
        args.next().is_none() && deals > 0 && samples > 0 && teacher_worlds > 0,
        "{usage}"
    );
    assert!(
        u32::try_from(teacher_worlds).is_ok(),
        "teacher_worlds exceeds u32"
    );
    assert!(
        deals
            .checked_mul(samples.min(36))
            .is_some_and(|max| u32::try_from(max).is_ok()),
        "potential record count exceeds u32",
    );

    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = BufWriter::new(File::create(path)?);
    write_header(&mut out, 0)?;
    let mut count = 0u32;
    // Bound the buffered records while preserving the original deal order.
    for start in (0..deals).step_by(256) {
        let seeds: Vec<u64> = (start..(start + 256).min(deals))
            .map(|_| rng.random())
            .collect();
        let records: Vec<_> = seeds
            .par_iter()
            .enumerate()
            .map(|(offset, &deal_seed)| {
                generate_deal(start + offset, deal_seed, samples, teacher_worlds)
            })
            .collect();
        for record in records.iter().flatten() {
            out.write_all(&record.to_bytes())?;
            count += 1;
        }
    }
    out.seek(SeekFrom::Start(COUNT_OFFSET))?;
    out.write_all(&count.to_le_bytes())?;
    out.flush()?;
    eprintln!("Wrote {count} SUECADS1 records from {deals} deals");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_size_matches_python_dtype() {
        assert_eq!(RECORD_BYTES, 487);
        let mut header = Vec::new();
        write_header(&mut header, 42).unwrap();
        assert_eq!(header, b"SUECADS1\x01\0\0\0\x2a\0\0\0\xe7\x01\0\0");
        assert_eq!(
            read_header(&mut header.as_slice(), 20 + 42 * 487).unwrap(),
            42
        );
    }

    #[test]
    fn record_round_trip() {
        let record = Record {
            observation: NeuralObservation {
                seq_len: 1,
                history_cards: std::array::from_fn(|i| if i == 0 { 14 } else { 40 }),
                history_seats: std::array::from_fn(|i| if i == 0 { 3 } else { 4 }),
                current_trick_len: 1,
                current_trick_winner_rel: 3,
                trick_number: 0,
                trick_points: 11,
                own_score: 9,
                opp_score: 12,
                voids_rel: [0, 1, 2, 4],
                current_trick_cards: [14, 40, 40],
                ego_hand: 0x80_0000_0002,
                played_mask: 1 << 14,
                legal_mask: 2,
                unseen_mask: 0x7f_ffff_bffd,
            },
            best_card: 1,
            final_own_points: 71,
            final_win: 1,
            hidden_owner: std::array::from_fn(|i| (i % 4) as u8),
            q_points: std::array::from_fn(|i| i as f32 / 64.0),
            q_win: std::array::from_fn(|i| 1.0 - i as f32 / 64.0),
        };
        let bytes = record.to_bytes();
        assert_eq!(
            &bytes[79..95],
            &[1, 3, 0, 11, 9, 12, 1, 71, 1, 0, 1, 2, 4, 14, 40, 40]
        );
        assert_eq!(&bytes[95..135], &record.hidden_owner);
        assert_eq!(&bytes[135..143], &record.observation.ego_hand.to_le_bytes());
        assert_eq!(&bytes[171..175], &record.q_points[1].to_le_bytes());
        assert_eq!(&bytes[327..331], &record.q_win[0].to_le_bytes());
        assert_eq!(Record::read_from(&mut bytes.as_slice()).unwrap(), record);
    }
}
