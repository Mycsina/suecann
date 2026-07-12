use crate::genome::{
    ActivationFn, AggregationFn, ConnGene, Genome, NodeGene, NodeType, FIRST_HIDDEN_ID,
};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;

pub struct TabuVetoList {
    pub dynamic_queue: Mutex<VecDeque<(usize, usize)>>,
    pub max_size: usize,
}

impl TabuVetoList {
    pub fn new(max_size: usize) -> Self {
        Self {
            dynamic_queue: Mutex::new(VecDeque::with_capacity(max_size)),
            max_size,
        }
    }

    pub fn is_tabu(&self, src: usize, dst: usize) -> bool {
        // 1. Static cycle check and input/bias destination check
        if src == dst {
            return true;
        }
        if dst <= sueca_solver::constants::BIAS_ID {
            return true;
        }

        // 2. Dynamic queue check
        let q = self.dynamic_queue.lock().unwrap();
        q.contains(&(src, dst))
    }

    pub fn add_tabu(&self, src: usize, dst: usize) {
        let mut q = self.dynamic_queue.lock().unwrap();
        if q.contains(&(src, dst)) {
            return;
        }
        if q.len() >= self.max_size {
            q.pop_front();
        }
        q.push_back((src, dst));
    }

    #[allow(dead_code)]
    pub fn clear(&self) {
        let mut q = self.dynamic_queue.lock().unwrap();
        q.clear();
    }

    /// Export all vetoed (src, dst) pairs for serialization.
    /// Clones the VecDeque under the lock — callable from any thread.
    pub fn dump_pairs(&self) -> Vec<(usize, usize)> {
        let q = self.dynamic_queue.lock().unwrap();
        q.iter().copied().collect()
    }

    /// Restore vetoed pairs from a previously saved snapshot.
    /// Clears the queue and replaces it with the given pairs.
    pub fn load_pairs(&self, pairs: &[(usize, usize)]) {
        let mut q = self.dynamic_queue.lock().unwrap();
        q.clear();
        for &pair in pairs {
            q.push_back(pair);
        }
    }
}

pub struct InnovationRegistry {
    pub next_innovation: usize,
    pub conns: HashMap<(usize, usize), usize>,
}

impl InnovationRegistry {
    pub fn new(next_innovation: usize) -> Self {
        Self {
            next_innovation,
            conns: HashMap::new(),
        }
    }

    pub fn get_or_create(&mut self, src: usize, dst: usize) -> usize {
        if let Some(&inno) = self.conns.get(&(src, dst)) {
            inno
        } else {
            let inno = self.next_innovation;
            self.conns.insert((src, dst), inno);
            self.next_innovation += 1;
            inno
        }
    }

    /// Export the full registry state for serialization.
    pub fn dump_state(&self) -> InnovationRegistryState {
        InnovationRegistryState {
            pairs: self.conns.iter().map(|(&k, &v)| (k, v)).collect(),
            next_innovation: self.next_innovation,
        }
    }

    /// Reconstruct a registry from a previously saved snapshot.
    pub fn from_state(state: InnovationRegistryState) -> Self {
        let conns: HashMap<(usize, usize), usize> = state.pairs.into_iter().collect();
        Self {
            next_innovation: state.next_innovation,
            conns,
        }
    }
}

/// Serializable snapshot of the InnovationRegistry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InnovationRegistryState {
    /// Flat list of ((src, dst), innovation_number) mappings.
    pub pairs: Vec<((usize, usize), usize)>,
    pub next_innovation: usize,
}

fn pick_random_connection<R: Rng>(genome: &Genome, rng: &mut R) -> Option<ConnGene> {
    let conns: Vec<ConnGene> = genome.conn_genes.to_vec();
    if conns.is_empty() {
        return None;
    }
    let idx = rng.gen_range(0..conns.len());
    Some(conns[idx].clone())
}

fn pick_random_enabled_connection<R: Rng>(genome: &Genome, rng: &mut R) -> Option<ConnGene> {
    let enabled: Vec<ConnGene> = genome
        .conn_genes
        .iter()
        .filter(|c| c.enabled)
        .cloned()
        .collect();
    if enabled.is_empty() {
        return None;
    }
    let idx = rng.gen_range(0..enabled.len());
    Some(enabled[idx].clone())
}

fn pick_random_node<R: Rng>(
    genome: &Genome,
    rng: &mut R,
    exclude_inputs: bool,
    exclude_bias: bool,
    exclude_outputs: bool,
) -> Option<NodeGene> {
    let mut candidates: Vec<NodeGene> = genome.node_genes.to_vec();
    if exclude_inputs {
        candidates.retain(|n| n.node_type != NodeType::INPUT);
    }
    if exclude_bias {
        candidates.retain(|n| n.node_type != NodeType::BIAS);
    }
    if exclude_outputs {
        candidates.retain(|n| n.node_type != NodeType::OUTPUT);
    }
    if candidates.is_empty() {
        return None;
    }
    let idx = rng.gen_range(0..candidates.len());
    Some(candidates[idx].clone())
}

pub fn mutate_add_node<R: Rng>(
    genome: &mut Genome,
    registry: &Mutex<InnovationRegistry>,
    _tabu_list: &TabuVetoList,
    rng: &mut R,
) -> bool {
    let conn = match pick_random_enabled_connection(genome, rng) {
        Some(c) => c,
        None => return false,
    };

    // Disable the old connection
    if let Some(c) = genome.get_conn_mut(conn.innovation) {
        c.enabled = false;
    }

    // Create a new hidden node
    let existing_ids = genome.node_ids();
    let max_id = existing_ids
        .iter()
        .max()
        .copied()
        .unwrap_or(FIRST_HIDDEN_ID - 1);
    let node_id = max_id + 1;

    let all_activations = [
        ActivationFn::IDENTITY,
        ActivationFn::NOT,
        ActivationFn::THRESHOLD,
    ];
    let all_aggregations = [AggregationFn::SUM, AggregationFn::MIN, AggregationFn::MAX];

    let act = all_activations[rng.gen_range(0..all_activations.len())];
    let agg = all_aggregations[rng.gen_range(0..all_aggregations.len())];

    let new_node = NodeGene::make(node_id, NodeType::HIDDEN, act, agg);
    genome.add_node(new_node);

    // Lock registry only for the two innovation lookups
    {
        let mut reg = registry.lock().unwrap();
        let inno1 = reg.get_or_create(conn.src, node_id);
        let inno2 = reg.get_or_create(node_id, conn.dst);
        genome.add_connection(ConnGene::make(inno1, conn.src, node_id, 1, true));
        genome.add_connection(ConnGene::make(inno2, node_id, conn.dst, conn.sign, true));
        genome.next_innovation = reg.next_innovation;
    }

    true
}

pub fn mutate_add_connection<R: Rng>(
    genome: &mut Genome,
    registry: &Mutex<InnovationRegistry>,
    tabu_list: &TabuVetoList,
    rng: &mut R,
) -> bool {
    // All the expensive work happens OUTSIDE the lock
    let order = genome.topological_order();
    let mut depth = HashMap::new();
    for (i, &nid) in order.iter().enumerate() {
        depth.insert(nid, i);
    }

    let existing: HashSet<(usize, usize)> =
        genome.conn_genes.iter().map(|c| (c.src, c.dst)).collect();

    let mut sources = Vec::new();
    let mut destinations = Vec::new();

    for &nid in &order {
        if let Some(node) = genome.get_node(nid) {
            if node.node_type != NodeType::OUTPUT {
                sources.push(nid);
            }
            if node.node_type != NodeType::INPUT && node.node_type != NodeType::BIAS {
                destinations.push(nid);
            }
        }
    }

    let mut candidates = Vec::new();
    for &src in &sources {
        let src_depth = depth[&src];
        for &dst in &destinations {
            if src_depth >= depth[&dst] {
                continue;
            }
            if !existing.contains(&(src, dst)) && !tabu_list.is_tabu(src, dst) {
                candidates.push((src, dst));
            }
        }
    }

    if candidates.is_empty() {
        return false;
    }

    let idx = rng.gen_range(0..candidates.len());
    let (src, dst) = candidates[idx];
    let sign = if rng.gen_bool(0.5) { 1 } else { -1 };

    // Lock registry only for the get_or_create call
    {
        let mut reg = registry.lock().unwrap();
        let inno = reg.get_or_create(src, dst);
        genome.add_connection(ConnGene::make(inno, src, dst, sign, true));
        genome.next_innovation = reg.next_innovation;
    }

    true
}

pub fn mutate_toggle_connection<R: Rng>(genome: &mut Genome, rng: &mut R) -> bool {
    let conn = match pick_random_connection(genome, rng) {
        Some(c) => c,
        None => return false,
    };

    if let Some(c) = genome.get_conn_mut(conn.innovation) {
        c.enabled = !c.enabled;
        true
    } else {
        false
    }
}

pub fn mutate_flip_sign<R: Rng>(genome: &mut Genome, rng: &mut R) -> bool {
    let conn = match pick_random_connection(genome, rng) {
        Some(c) => c,
        None => return false,
    };

    if let Some(c) = genome.get_conn_mut(conn.innovation) {
        c.sign = -c.sign;
        true
    } else {
        false
    }
}

pub fn mutate_change_activation<R: Rng>(
    genome: &mut Genome,
    rng: &mut R,
    allow_output: bool,
) -> bool {
    let node = match pick_random_node(genome, rng, true, true, !allow_output) {
        Some(n) => n,
        None => return false,
    };

    let all_activations = [
        ActivationFn::IDENTITY,
        ActivationFn::NOT,
        ActivationFn::THRESHOLD,
    ];
    let current = node.activation_fn;
    let choices: Vec<ActivationFn> = all_activations
        .iter()
        .copied()
        .filter(|&a| a != current)
        .collect();
    if choices.is_empty() {
        return false;
    }

    let new_fn = choices[rng.gen_range(0..choices.len())];
    if let Some(n) = genome.get_node_mut(node.id) {
        n.activation_fn = new_fn;
        true
    } else {
        false
    }
}

pub fn mutate_change_aggregation<R: Rng>(genome: &mut Genome, rng: &mut R) -> bool {
    let node = match pick_random_node(genome, rng, true, true, true) {
        Some(n) => n,
        None => return false,
    };

    let all_aggregations = [AggregationFn::SUM, AggregationFn::MIN, AggregationFn::MAX];
    let current = node.aggregation_fn;
    let choices: Vec<AggregationFn> = all_aggregations
        .iter()
        .copied()
        .filter(|&a| a != current)
        .collect();
    if choices.is_empty() {
        return false;
    }

    let new_fn = choices[rng.gen_range(0..choices.len())];
    if let Some(n) = genome.get_node_mut(node.id) {
        n.aggregation_fn = new_fn;
        true
    } else {
        false
    }
}

/// Classification of mutations applied in a single call to `apply_mutations`.
/// Used to decide whether PFS-NEAT validation is needed (structural changes
/// can be catastrophic; parameter tweaks are inherently incremental).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutationOutcome {
    /// No mutation was applied.
    None,
    /// At least one structural mutation was applied (add_node or add_conn).
    Structural,
    /// Only non-structural mutations were applied (toggle, flip_sign,
    /// change_activation, change_aggregation).
    NonStructural,
}

#[allow(clippy::too_many_arguments)]
pub fn apply_mutations<R: Rng>(
    genome: &mut Genome,
    registry: &Mutex<InnovationRegistry>,
    tabu_list: &TabuVetoList,
    rng: &mut R,
    p_add_node: f64,
    p_add_conn: f64,
    p_toggle_conn: f64,
    p_flip_sign: f64,
    p_change_act: f64,
    p_change_agg: f64,
    allow_output_act: bool,
) -> MutationOutcome {
    let mut structural = false;
    let mut non_structural = false;

    if rng.gen_bool(p_add_node) && mutate_add_node(genome, registry, tabu_list, rng) {
        structural = true;
    }
    if rng.gen_bool(p_add_conn) && mutate_add_connection(genome, registry, tabu_list, rng) {
        structural = true;
    }
    if rng.gen_bool(p_toggle_conn) && mutate_toggle_connection(genome, rng) {
        non_structural = true;
    }
    if rng.gen_bool(p_flip_sign) && mutate_flip_sign(genome, rng) {
        non_structural = true;
    }
    if rng.gen_bool(p_change_act) && mutate_change_activation(genome, rng, allow_output_act) {
        non_structural = true;
    }
    if rng.gen_bool(p_change_agg) && mutate_change_aggregation(genome, rng) {
        non_structural = true;
    }

    if structural {
        MutationOutcome::Structural
    } else if non_structural {
        MutationOutcome::NonStructural
    } else {
        MutationOutcome::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::Genome;
    use sueca_solver::constants::{BIAS_ID, INPUT_START};

    #[test]
    fn test_tabu_static_rules() {
        let tabu = TabuVetoList::new(10);
        // Self loop
        assert!(tabu.is_tabu(5, 5));
        // Input as destination
        assert!(tabu.is_tabu(10, INPUT_START));
        // Bias as destination
        assert!(tabu.is_tabu(10, BIAS_ID));
        // Allowed connection (forward from input to hidden/output)
        assert!(!tabu.is_tabu(INPUT_START, 45));
    }

    #[test]
    fn test_tabu_dynamic_queue() {
        let tabu = TabuVetoList::new(3);
        // Initially empty
        assert!(!tabu.is_tabu(15, 45));

        tabu.add_tabu(15, 45);
        assert!(tabu.is_tabu(15, 45));

        tabu.add_tabu(16, 45);
        tabu.add_tabu(17, 45);

        // 3 items in queue now: (15,45), (16,45), (17,45)
        assert!(tabu.is_tabu(15, 45));
        assert!(tabu.is_tabu(16, 45));
        assert!(tabu.is_tabu(17, 45));

        // Add 4th item, (15,45) should be popped (FIFO)
        tabu.add_tabu(18, 45);
        assert!(!tabu.is_tabu(15, 45));
        assert!(tabu.is_tabu(16, 45));
        assert!(tabu.is_tabu(17, 45));
        assert!(tabu.is_tabu(18, 45));
    }

    #[test]
    fn test_tabu_blocks_mutation() {
        let mut genome = Genome::initial();
        let registry = Mutex::new(InnovationRegistry::new(0));
        let max_base_pairs = genome.node_genes.len() * genome.node_genes.len();
        let tabu = TabuVetoList::new(max_base_pairs + 1);
        let mut rng = rand::thread_rng();

        // Initially we can add connections
        let before_conns = genome.conn_genes.len();
        let success = mutate_add_connection(&mut genome, &registry, &tabu, &mut rng);
        assert!(success);
        assert_eq!(genome.conn_genes.len(), before_conns + 1);

        // Clear and add all potential connections to Tabu list
        let order = genome.topological_order();
        for &src in &order {
            for &dst in &order {
                tabu.add_tabu(src, dst);
            }
        }

        // Now mutate_add_connection must return false because all options are tabu
        let success_tabu = mutate_add_connection(&mut genome, &registry, &tabu, &mut rng);
        assert!(!success_tabu);
    }
}
