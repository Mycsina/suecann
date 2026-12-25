/* tslint:disable */
/* eslint-disable */

export class SuecaLabSession {
    free(): void;
    [Symbol.dispose](): void;
    current_player(): number;
    /**
     * Public-only live coach snapshot for human seat 0.
     * Strictly refuses non-human turns and terminal states to guarantee zero hidden-hand leakage.
     */
    get_human_coach_snapshot(): string;
    /**
     * Legacy WANN inspector evaluation. Blocked for opponent/partner seats during live play
     * unless `allow_research` is explicitly enabled or the deal has ended.
     */
    get_realtime_bot_eval(seat_idx: number, allow_research: boolean): string;
    get_state_json(): string;
    is_game_over(): boolean;
    is_neural_loaded(): boolean;
    /**
     * Load SUECANN2 weights once and reuse them across subsequent deals.
     */
    load_neural_weights(bytes: Uint8Array): void;
    constructor(genome_json: string, seed: bigint);
    play_bot_turn(): number;
    play_player_card(card: number): void;
    /**
     * Start a fresh deal using the given seed without reloading neural or WANN weights.
     */
    reset_deal(seed: bigint): void;
    set_bot_types(bot1: number, bot2: number, bot3: number): void;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_suecalabsession_free: (a: number, b: number) => void;
    readonly suecalabsession_current_player: (a: number) => number;
    readonly suecalabsession_get_human_coach_snapshot: (a: number) => [number, number, number, number];
    readonly suecalabsession_get_realtime_bot_eval: (a: number, b: number, c: number) => [number, number, number, number];
    readonly suecalabsession_get_state_json: (a: number) => [number, number];
    readonly suecalabsession_is_game_over: (a: number) => number;
    readonly suecalabsession_is_neural_loaded: (a: number) => number;
    readonly suecalabsession_load_neural_weights: (a: number, b: number, c: number) => [number, number];
    readonly suecalabsession_new: (a: number, b: number, c: bigint) => [number, number, number];
    readonly suecalabsession_play_bot_turn: (a: number) => [number, number, number];
    readonly suecalabsession_play_player_card: (a: number, b: number) => [number, number];
    readonly suecalabsession_reset_deal: (a: number, b: bigint) => void;
    readonly suecalabsession_set_bot_types: (a: number, b: number, c: number, d: number) => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
