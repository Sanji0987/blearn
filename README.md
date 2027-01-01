# blearn

Machine learning building blocks written in [Blood](https://github.com/anomalyco/blood). It follows scikit-learn's behaviour and runs natively or as WebAssembly.

**This is early work.** There are no models yet, only the parts you need before training one. The API will change.

## What's here

- **Data:** matrices, CSV parsing, means, variances, quantiles and ranks
- **Metrics:** R², MSE, MAE, ROC curves, ROC AUC, Pearson and Spearman
- **Cross-validation:** KFold, StratifiedKFold, GroupKFold and LeaveOneGroupOut

Preprocessing and linear models come later. See the [roadmap](docs/ROADMAP.md).

## Example

You need Blood 0.0.25. Save this as `bench/src/example.blood`:

```blood
namespace bench.example

pub fn main() needs { std.sys.Stdio } fails { blearn.core.Error, std.sys.IoError } {
    let csv: [u8] = "x1,x2,y\n1,5,10\n2,3,12\n3,8,19\n4,1,21\n"
    let table = blearn.core.parse_csv_bytes(csv, blearn.core.CsvOptions {})?
    let (x, y) = table.split_col(2u64)?
    let (means, vars) = blearn.core.col_means_and_vars(x.view(), 0u64)?

    let pred: [f64] = [11.0, 13.0, 18.0, 20.0]
    let r2 = blearn.metrics.r2_score(y, pred)?
    let mae = blearn.metrics.mean_absolute_error(y, pred)?

    // Rows from the same group never end up in both train and validation.
    let groups: [i64] = [1, 1, 2, 2]
    let folds = blearn.split.GroupKFold { n_splits: 2 }.split(groups)?

    std.sys.Stdio.write_out("mean x1 = ${means[0u64]}, var x1 = ${vars[0u64]}\n")?
    std.sys.Stdio.write_out("R2 = $r2, MAE = $mae, folds = ${folds.len()}\n")?
}
```

```sh
blood build bench.example.main --release -o example
./example
# mean x1 = 2.5, var x1 = 1.25
# R2 = 0.9529411764705882, MAE = 1.0, folds = 2
```

## Speed

One laptop (i7-13700H), one thread, 100,000 rows:

| Task | blearn | Python | |
|---|---:|---:|---:|
| Parse a 10-column CSV | 12.7 ms | 71.7 ms (NumPy) | 5.6× |
| ROC AUC | 3.5 ms | 26.0 ms (scikit-learn) | 7.5× |
| GroupKFold, 5 folds | 1.3 ms | 8.1 ms (scikit-learn) | 6.2× |
| Spearman | 12.1 ms | 21.5 ms (SciPy) | 1.8× |
| Copy 80,000 rows of 40 columns | 6.5 ms | 7.4 ms (NumPy) | about even |

[BENCHMARKS.md](BENCHMARKS.md) has the full tables and how to rerun them.

## Accuracy

Results are compared with scikit-learn, NumPy and SciPy on 1,080 random cases. On targets with a huge offset, such as values near 1e15, blearn's R² can differ from scikit-learn's because it avoids a rounding error there.

## Known problems

- R², Pearson and column statistics are much slower in WebAssembly than native.

## WebAssembly

The `wasm/` package compiles to `wasm32-unknown-unknown` with zero host imports:

```sh
blood build blearn.wasm.root --emit cdylib --target wasm32-unknown-unknown --opt 3 -o blearn.wasm
```

`web/lib/blearn-client.mjs` runs the WASM module inside a Web Worker with generation-tagged dataset handles, structured errors, cancellation, and automatic restart on traps. Interactive browser demos come next.

Pages that load WebAssembly and module Web Workers must be served over HTTP rather than `file://`:

```sh
python3 -m http.server 8000
```

The browser Web Worker client has been tested in Chromium. Firefox and Safari are untested. Details are in the [WebAssembly notes](docs/WASM_FEASIBILITY.md).

## Tests

```sh
blood check && blood lint
blood test --release --skip-tag prop
blood test --tag prop --seeds 0:128

uv sync
.venv/bin/python oracle/diff_verify.py
oracle/check_all.sh   # everything above, plus the two checks below
```

- `oracle/fuzz.py` compares random inputs, including extreme ones, with exact fractions or scikit-learn. It also checks that the WebAssembly builds match native.
- `oracle/edge.py` tries bad input, odd CSV files, matrix views with gaps, shuffled splits and 5 million rows.

## License

BSD-3-Clause. Parts are ported from scikit-learn; see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
