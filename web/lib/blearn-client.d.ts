export const ABI_VERSION: 1;

export const LIMITS: Readonly<{
  MAX_ELEMENTS: number;
  MAX_ROWS: number;
  MAX_COLS: number;
  MAX_CSV_BYTES: number;
  MAX_HISTOGRAM_BINS: number;
  MAX_QUANTILES: number;
  MAX_SAFE_INT: number;
}>;

export type BlearnErrorKind =
  | 'Empty'
  | 'Shape'
  | 'DimensionOverflow'
  | 'NonFinite'
  | 'IndexOutOfBounds'
  | 'BadOption'
  | 'Singular'
  | 'NotConverged'
  | 'CsvSyntax'
  | 'CsvRagged'
  | 'CsvCell'
  | 'InvalidHandle'
  | 'HandleTableFull'
  | 'LimitExceeded'
  | 'NonIntegerCell'
  | 'StaleHandle'
  | 'Cancelled'
  | 'OutOfMemory'
  | 'WasmTrap'
  | 'AbiMismatch'
  | 'WorkerError'
  | 'InvalidArgument';

export const ERROR_CODES: Readonly<Record<BlearnErrorKind, number>>;

export type CvStrategyName =
  | 'kfold'
  | 'stratified_kfold'
  | 'group_kfold'
  | 'leave_one_group_out';

export const CV_STRATEGIES: Readonly<Record<CvStrategyName, number>>;

export class BlearnError extends Error {
  readonly kind: BlearnErrorKind;
  readonly code: number;
  readonly details: Readonly<Record<string, unknown>>;
  readonly rawFields: readonly bigint[];
  constructor(
    kind: BlearnErrorKind,
    code: number,
    message: string,
    details?: Record<string, unknown>,
    rawFields?: bigint[],
  );
  toJSON(): Record<string, unknown>;
  static fromJSON(obj: unknown): BlearnError;
}

export type WasmSource = string | URL | ArrayBuffer | ArrayBufferView;

export interface CsvParseOptions {
  hasHeader?: boolean;
  delimiter?: string;
  trimWhitespace?: boolean;
  strictQuotes?: boolean;
  skipBlankLines?: boolean;
}

export interface DescribeOptions {
  ddof?: number;
  quantiles?: Float64Array | readonly number[];
}

export interface DescribeResult {
  mean: number;
  variance: number;
  stdDev: number;
  quantiles: Float64Array;
}

export interface HistogramResult {
  counts: Uint32Array;
  edges: Float64Array;
}

export interface BoxplotResult {
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
  iqr: number;
  lowerWhisker: number;
  upperWhisker: number;
  outlierIndices: Uint32Array;
}

export interface ColumnStatsResult {
  means: Float64Array;
  variances: Float64Array;
}

export interface ColumnSummaryOptions {
  ddof?: number;
  nBins?: number;
}

export interface ColumnSummaryResult {
  count: number;
  mean: number;
  variance: number;
  stdDev: number;
  boxplot: BoxplotResult;
  histogram: HistogramResult;
}

export interface CorrelateOptions {
  includeRanks?: boolean;
}

export interface CorrelateResult {
  pearson: number;
  spearman: number;
  ranksX?: Float64Array;
  ranksY?: Float64Array;
}

export interface SplitAssignOptions {
  strategy: CvStrategyName | number;
  nSamples?: number;
  values?: BigInt64Array | Int32Array | readonly (number | bigint)[];
  nSplits?: number;
  shuffle?: boolean;
  seed?: number | bigint;
}

export interface SplitAssignResult {
  nSplits: number;
  nSamples: number;
  foldCounts: Uint32Array;
  foldOf: Uint32Array;
}

export interface CvSummaryOptions {
  labels?: BigInt64Array | Int32Array | readonly (number | bigint)[];
  groups?: BigInt64Array | Int32Array | readonly (number | bigint)[];
}

export interface CvFoldSummaryResult {
  nSplits: number;
  nSamples: number;
  nGroups: number;
  trainCounts: Uint32Array;
  valCounts: Uint32Array;
  classes: BigInt64Array;
  classTotals: Uint32Array;
  foldClassCounts: Uint32Array;
  leakedGroups: BigInt64Array;
  leakedValSamplesPerFold: Uint32Array;
  totalLeakedValSamples: number;
  sampleIsLeaked: Uint8Array;
}

export interface DatasetCvOptions {
  strategy: CvStrategyName | number;
  labelCol?: number;
  groupCol?: number;
  nSplits?: number;
  shuffle?: boolean;
  seed?: number | bigint;
}

export interface DatasetCvResult extends CvFoldSummaryResult {
  foldOf: Uint32Array;
}

export interface ClientStatsResult {
  liveDatasets: number;
  lastResultBytes: number;
  memoryBytes: number;
  generation: number;
}

export class DatasetHandle {
  readonly id: bigint;
  readonly generation: number;
  readonly rows: number;
  readonly cols: number;
  readonly headers: readonly string[];
  readonly destroyed: boolean;

  setCell(row: number, col: number, value: number): Promise<void>;
  addRow(values: Float64Array | readonly number[]): Promise<{ rows: number; cols: number }>;
  removeRow(row: number): Promise<{ rows: number; cols: number }>;
  getColumn(col: number): Promise<Float64Array>;
  extractIntColumn(col: number): Promise<BigInt64Array>;
  colStats(ddof?: number): Promise<ColumnStatsResult>;
  colSummary(col: number, options?: ColumnSummaryOptions): Promise<ColumnSummaryResult>;
  correlate(colX: number, colY: number, options?: CorrelateOptions): Promise<CorrelateResult>;
  cv(options: DatasetCvOptions): Promise<DatasetCvResult>;
  destroy(): Promise<void>;
}

export class BlearnClient {
  readonly generation: number;
  readonly disposed: boolean;

  static create(wasmSource: WasmSource, options?: { workerUrl?: string | URL }): Promise<BlearnClient>;
  cancel(): Promise<void>;
  dispose(): Promise<void>;
  stats(): Promise<ClientStatsResult>;
  loadCsv(bytesOrText: string | Uint8Array | ArrayBuffer, options?: CsvParseOptions): Promise<DatasetHandle>;
  loadMatrix(
    data: Float64Array | readonly number[],
    rows: number,
    cols: number,
    headers?: readonly string[],
  ): Promise<DatasetHandle>;
  describe(xs: Float64Array | readonly number[], options?: DescribeOptions): Promise<DescribeResult>;
  histogram(xs: Float64Array | readonly number[], nBins: number): Promise<HistogramResult>;
  boxplot(xs: Float64Array | readonly number[]): Promise<BoxplotResult>;
  pearsonr(x: Float64Array | readonly number[], y: Float64Array | readonly number[]): Promise<number>;
  spearmanr(x: Float64Array | readonly number[], y: Float64Array | readonly number[]): Promise<number>;
  rankdata(xs: Float64Array | readonly number[]): Promise<Float64Array>;
  splitAssign(options: SplitAssignOptions): Promise<SplitAssignResult>;
  cvSummary(
    foldOf: Uint32Array | readonly number[],
    nSplits: number,
    options?: CvSummaryOptions,
  ): Promise<CvFoldSummaryResult>;
}

export interface FrameCoalescerOptions<TPayload, TResult> {
  onResult?: (result: TResult, payload: TPayload) => void;
  onError?: (err: unknown, payload: TPayload) => void;
  scheduleFrame?: (cb: () => void) => () => void;
}

export interface FrameCoalescer<TPayload> {
  schedule(payload: TPayload): void;
  cancel(): void;
  stats(): {
    scheduledCount: number;
    dispatchedCount: number;
    appliedCount: number;
    droppedStaleCount: number;
  };
}

export function createFrameCoalescer<TPayload, TResult>(
  run: (payload: TPayload) => Promise<TResult>,
  options?: FrameCoalescerOptions<TPayload, TResult>,
): FrameCoalescer<TPayload>;
