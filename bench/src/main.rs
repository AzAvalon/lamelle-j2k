//! The JPEG 2000 benchmark: lamelle-j2k against j2k 0.15 (on one thread), petunia-jpeg2000 (full size
//! only) and OpenJPEG (C), at full size and at 1/2, 1/4 and 1/8 (`reduce` 1, 2 and 3).
//!
//!   lamelle-j2k-bench run --corpus <name>=<dir> ... [--decoders a,b] [--external <id>=<command>]
//!                         [--rounds 9] [--reps 5] [--reduce 0,1,2] [--scenario <name>]
//!                         [--flags <text>] --out <dir>
//!   lamelle-j2k-bench time --decoder <id> --dir <dir> --reduce <r> --reps <n>   (one measurement)
//!   lamelle-j2k-bench external <id> -reps <n> [-reduce <r>] <files> | -fnv [-reduce <r>] <files>
//!   lamelle-j2k-bench level      (the instruction set lamelle-j2k uses here)
//!
//! Every file of a corpus is in memory. A measurement is a child process: one untimed decode
//! of each file, two warm-up passes, then `reps` timed passes, the median kept, and the child's peak memory. The parent runs `rounds`
//! rounds, each decoder once per round, the order rotating, and keeps the median of the rounds.
//!
//! Before timing, each decoder's samples are compared with j2k's (the crate lamelle-j2k derives
//! from): lamelle-j2k must be identical, or the run fails; the others' largest difference of a
//! sample is recorded.
//!
//! An external decoder (`--external`) is a command that takes `-reps <n> [-reduce <r>] <files>`
//! and prints `median_ms=<ms>` (and `files=<n>`, the files it decodes, when not all), and with
//! `-fnv [-reduce <r>] <files>` prints the FNV-1a 64 of each file's samples (`failed` for a file it
//! does not decode), which the run compares with j2k's. `external` makes this binary one: on
//! WebAssembly (wasm32-wasip1, run by Node.js: `make bench-wasm`) it is what it is for. An
//! external's id is `<lib>@<variant>` or `<lib>`; `--scenario` names the processor family of the
//! rows (default: this machine's), after the scale: `1/2 x86_64`, `1/1 wasm32`.

use lamelle_j2k_bench::Error;
use lamelle_j2k_bench::j2k::{Decode, decoder};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|it| it == name)
        .and_then(|at| args.get(at + 1))
        .cloned()
}

/// The `.j2k`, `.j2c` and `.jp2` files of `dir`, sorted.
fn files(dir: &Path) -> Result<Vec<PathBuf>, Error> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .map(|it| it.map(|entry| entry.path()))
        .collect::<Result<_, _>>()?;
    files.retain(|it| {
        it.extension()
            .is_some_and(|ext| ext == "j2k" || ext == "j2c" || ext == "jp2")
    });
    files.sort();
    if files.is_empty() {
        return Err(format!("no JPEG 2000 file in {}", dir.display()).into());
    }
    Ok(files)
}

fn read(files: &[PathBuf]) -> Result<Vec<Vec<u8>>, Error> {
    Ok(files.iter().map(std::fs::read).collect::<Result<_, _>>()?)
}

/// The largest resident set of this process, in MiB (Linux).
fn peak_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|it| it.starts_with("VmHWM:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1024.0)
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(f64::NAN)
}

/// FNV-1a 64 with the offset 1469598103934665603, as the external commands compute it.
fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(1_469_598_103_934_665_603, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// One untimed decode of each file, two warm-up passes, then `reps` timed passes over the files
/// `decoder` decodes (the others are counted out): the median and the least pass in ms, the files decoded and their output bytes.
fn timed(
    decoder: &mut dyn Decode,
    all: &[Vec<u8>],
    reduce: u8,
    reps: usize,
) -> Result<(f64, f64, usize, usize), Error> {
    let mut out = Vec::new();
    let mut bytes = 0;
    let data: Vec<&Vec<u8>> = all
        .iter()
        .filter(|file| {
            let ok = decoder.decode(file, reduce, &mut out).is_ok();
            bytes += if ok { out.len() } else { 0 };
            ok
        })
        .collect();
    let mut pass = || -> Result<f64, Error> {
        let start = Instant::now();
        for file in &data {
            decoder.decode(file, reduce, &mut out)?;
            std::hint::black_box(&out);
        }
        Ok(start.elapsed().as_secs_f64() * 1e3)
    };
    pass()?;
    pass()?;
    let mut times = (0..reps).map(|_| pass()).collect::<Result<Vec<_>, _>>()?;
    let min = times.iter().copied().fold(f64::INFINITY, f64::min);
    Ok((median(&mut times), min, data.len(), bytes))
}

/// One measurement: prints `<median ms> <min ms> <peak MiB> <files> <output bytes>` for a pass.
fn time(args: &[String]) -> Result<(), Error> {
    let id = arg(args, "--decoder").ok_or("--decoder")?;
    let dir = PathBuf::from(arg(args, "--dir").ok_or("--dir")?);
    let reps: usize = arg(args, "--reps").unwrap_or_else(|| "5".into()).parse()?;
    let reduce: u8 = arg(args, "--reduce")
        .unwrap_or_else(|| "0".into())
        .parse()?;
    let all = read(&files(&dir)?)?;
    let (median, min, count, bytes) = timed(decoder(&id)?.as_mut(), &all, reduce, reps)?;
    println!(
        "{median} {min} {} {count} {bytes} {}",
        peak_mib().unwrap_or(f64::NAN),
        level_of(&id)
    );
    Ok(())
}

/// This binary as an external decoder (the commands of `--external`).
fn external(args: &[String]) -> Result<(), Error> {
    const USAGE: &str =
        "external <id> -reps <n> [-reduce <r>] <files> | -fnv [-reduce <r>] <files>";
    let id = args.get(2).ok_or(USAGE)?;
    let mut rest = args.iter().skip(3);
    let (mut reps, mut fnv, mut reduce) = (None, false, 0_u8);
    let mut names = Vec::new();
    while let Some(word) = rest.next() {
        match word.as_str() {
            "-fnv" => fnv = true,
            "-reps" => reps = Some(rest.next().ok_or(USAGE)?.parse::<usize>()?),
            "-reduce" => reduce = rest.next().ok_or(USAGE)?.parse()?,
            _ => names.push(PathBuf::from(word)),
        }
    }
    let mut decoder = decoder(id)?;
    let all = read(&names)?;
    if fnv {
        let mut out = Vec::new();
        for file in &all {
            match decoder.decode(file, reduce, &mut out) {
                Ok(()) => println!("{:016x}", fnv1a64(&out)),
                Err(_) => println!("failed"),
            }
        }
        return Ok(());
    }
    let (median, _, count, _) = timed(decoder.as_mut(), &all, reduce, reps.ok_or(USAGE)?)?;
    println!("median_ms={median}");
    println!("files={count}");
    println!("level={}", level_of(id));
    Ok(())
}

/// The instruction set of a decoder in this process: lamelle-j2k says it, the others do not.
fn level_of(id: &str) -> &'static str {
    if id.contains("lamelle") {
        lamelle_j2k::simd_level()
    } else {
        "-"
    }
}

fn main() -> std::process::ExitCode {
    use std::process::ExitCode;
    let args: Vec<String> = std::env::args().collect();
    let result = match args.get(1).map(String::as_str) {
        Some("time") => time(&args).map(|()| true),
        Some("external") => external(&args).map(|()| true),
        Some("level") => {
            println!("{}", lamelle_j2k::simd_level());
            Ok(true)
        }
        #[cfg(not(target_family = "wasm"))]
        Some("run") => native::run(&args),
        #[cfg(not(target_family = "wasm"))]
        Some("spin") => native::spin(&args).map(|()| true),
        _ => Err("usage: lamelle-j2k-bench run|time|external|level|spin (see the source)".into()),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("lamelle-j2k-bench: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(not(target_family = "wasm"))]
mod native {
    use super::{arg, files, fnv1a64, median};
    use lamelle_j2k_bench::Error;
    use lamelle_j2k_bench::j2k::{AVX512, DECODERS, decoder, lib, max_reduce};
    use std::fmt::Write as _;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::time::Instant;

    fn pairs(args: &[String], name: &str) -> Result<Vec<(String, String)>, Error> {
        args.windows(2)
            .filter(|pair| pair[0] == name)
            .map(|pair| {
                pair[1]
                    .split_once('=')
                    .map(|(a, b)| (a.to_string(), b.to_string()))
                    .ok_or_else(|| format!("{name} {}: <name>=<value>", pair[1]).into())
            })
            .collect()
    }

    /// Endless decode loop of one decoder over a corpus, for a profiler: `--seconds` long.
    pub fn spin(args: &[String]) -> Result<(), Error> {
        let id = arg(args, "--decoder").ok_or("--decoder")?;
        let dir = PathBuf::from(arg(args, "--dir").ok_or("--dir")?);
        let reduce: u8 = arg(args, "--reduce")
            .unwrap_or_else(|| "0".into())
            .parse()?;
        let seconds: f64 = arg(args, "--seconds")
            .unwrap_or_else(|| "10".into())
            .parse()?;
        let all: Vec<Vec<u8>> = files(&dir)?
            .iter()
            .map(std::fs::read)
            .collect::<Result<_, _>>()?;
        let mut decoder = decoder(&id)?;
        let mut out = Vec::new();
        let start = Instant::now();
        let mut passes = 0;
        while start.elapsed().as_secs_f64() < seconds {
            for file in &all {
                let _ = decoder.decode(file, reduce, &mut out);
                std::hint::black_box(&out);
            }
            passes += 1;
        }
        println!("{passes} passes");
        Ok(())
    }

    /// How `id`'s samples compare with `reference`'s: `same`, or the files that differ and the
    /// largest difference of a sample (16-bit samples when `wide`).
    fn parity(
        id: &str,
        data: &[Vec<u8>],
        reference: &[Vec<u8>],
        wide: &[bool],
        reduce: u8,
    ) -> Result<(String, Vec<bool>), Error> {
        let mut decoder = decoder(id)?;
        let mut decoded = Vec::new();
        let (mut differ, mut largest, mut failed, mut samples, mut off) =
            (0, 0_i64, 0, 0_u64, 0_u64);
        let mut out = Vec::new();
        for ((file, expected), &wide) in data.iter().zip(reference).zip(wide) {
            let ok = decoder.decode(file, reduce, &mut out).is_ok();
            decoded.push(ok);
            if !ok {
                failed += 1;
                continue;
            }
            if out.len() != expected.len() {
                differ += 1;
                largest = i64::MAX;
                continue;
            }
            if out != *expected {
                differ += 1;
                let pairs: Vec<(i64, i64)> = if wide {
                    out.as_chunks::<2>()
                        .0
                        .iter()
                        .zip(expected.as_chunks::<2>().0)
                        .map(|(&a, &b)| {
                            (
                                i64::from(u16::from_ne_bytes(a)),
                                i64::from(u16::from_ne_bytes(b)),
                            )
                        })
                        .collect()
                } else {
                    out.iter()
                        .zip(expected)
                        .map(|(&a, &b)| (i64::from(a), i64::from(b)))
                        .collect()
                };
                samples += pairs.len() as u64;
                off += pairs.iter().filter(|(a, b)| a != b).count() as u64;
                largest = largest.max(pairs.iter().map(|(a, b)| (a - b).abs()).max().unwrap_or(0));
            }
        }
        let text = if differ == 0 && failed == 0 {
            "same".into()
        } else {
            format!(
                "{differ} differ (max {largest}, {:.4} % of their samples), {failed} refused",
                100.0 * off as f64 / samples.max(1) as f64
            )
        };
        Ok((text, decoded))
    }

    #[allow(clippy::too_many_lines)]
    pub fn run(args: &[String]) -> Result<bool, Error> {
        let out = PathBuf::from(arg(args, "--out").ok_or("--out")?);
        let rounds: usize = arg(args, "--rounds")
            .unwrap_or_else(|| "9".into())
            .parse()?;
        let reps = arg(args, "--reps").unwrap_or_else(|| "5".into());
        let reduces: Vec<u8> = arg(args, "--reduce")
            .unwrap_or_else(|| "0,1,2".into())
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        let only: Option<Vec<String>> =
            arg(args, "--decoders").map(|it| it.split(',').map(String::from).collect());
        let corpora = pairs(args, "--corpus")?;
        let externals = pairs(args, "--external")?;
        let flags = arg(args, "--flags").unwrap_or_default();
        // the scenario of the rows names the scale and the processor family
        let platform = arg(args, "--scenario").unwrap_or_else(|| std::env::consts::ARCH.into());
        let mut rows = Vec::new();
        let cpu = cpu_model().replace('"', "");
        std::fs::create_dir_all(&out)?;
        let exe = std::env::current_exe()?;
        let mut ok = true;
        let mut cells = String::from(
            "corpus\tfiles\tdecoder\treduce\tmedian_ms\tmin_ms\tpeak_mib\tmb_s\tparity\n",
        );
        let mut table = format!(
            "# JPEG 2000, {}\n\n{flags}\n\n| corpus | reduce | decoder | ms/tile | MB/s | x j2k | x OpenJPEG | parity vs j2k |\n|---|---|---|---|---|---|---|---|\n",
            cpu_model()
        );
        let has_avx512 = lamelle_j2k::simd_level() == "avx512";
        if !has_avx512
            && only
                .as_ref()
                .is_some_and(|only| only.iter().any(|x| x == AVX512))
        {
            eprintln!("{AVX512}: skipped, lamelle-j2k does not use AVX-512 on this processor");
        }
        let own: Vec<(&str, Option<&str>)> = DECODERS
            .iter()
            .copied()
            .filter(|(id, _)| match &only {
                Some(only) => only.iter().any(|x| x == id),
                None => !id.starts_with("ycbcr-"),
            })
            .filter(|(id, _)| *id != AVX512 || has_avx512)
            .collect();
        let tables = lamelle_j2k_bench::ycbcr::YcbcrTables::openslide();
        for (name, dir) in &corpora {
            let list = files(Path::new(dir))?;
            let data: Vec<Vec<u8>> = list.iter().map(std::fs::read).collect::<Result<_, _>>()?;
            let wide: Vec<bool> = data
                .iter()
                .map(|it| lamelle_j2k::read_header(it).map(|h| h.bit_depth > 8))
                .collect::<Result<_, _>>()?;
            for &reduce in &reduces {
                // the files j2k decodes at this scale (not every codestream has `reduce` levels)
                let mut j2k = decoder("j2k")?;
                let (mut kept, mut reference, mut kept_wide) = (Vec::new(), Vec::new(), Vec::new());
                let mut kept_paths = Vec::new();
                for ((file, &wide), path) in data.iter().zip(&wide).zip(&list) {
                    let mut pixels = Vec::new();
                    if j2k.decode(file, reduce, &mut pixels).is_ok() {
                        kept_paths.push(path.clone());
                        kept.push(file.clone());
                        reference.push(pixels);
                        kept_wide.push(wide);
                    }
                }
                if kept.is_empty() {
                    continue;
                }
                let (data, wide) = (&kept, &kept_wide);
                // the `ycbcr-*` decoders against j2k's pixels with lamelle's YCbCr pass
                let converted: Vec<Vec<u8>> = reference
                    .iter()
                    .map(|pixels| {
                        let mut rgb = Vec::new();
                        lamelle_j2k_bench::ycbcr::convert(&tables, pixels, 3, true, &mut rgb);
                        rgb
                    })
                    .collect();
                let ids: Vec<(String, Option<&str>, Option<String>)> = own
                    .iter()
                    .map(|&(id, cap)| (id.to_string(), cap, None))
                    .chain(
                        externals
                            .iter()
                            .map(|(id, cmd)| (id.clone(), None, Some(cmd.clone()))),
                    )
                    .filter(|(id, ..)| max_reduce(id) >= reduce)
                    .collect();
                let mut parities = Vec::new();
                // the files each decoder decodes
                let mut decodes = Vec::new();
                for (id, _, command) in &ids {
                    let expected = if id.starts_with("ycbcr-") {
                        &converted
                    } else {
                        &reference
                    };
                    let (parity, decoded) = match command {
                        None => parity(id, data, expected, wide, reduce)?,
                        Some(command) => external_parity(command, &kept_paths, expected, reduce)?,
                    };
                    if (id.starts_with("lamelle-j2k") || id.starts_with("ycbcr-lamelle"))
                        && parity != "same"
                    {
                        eprintln!("{name} r{reduce} {id}: {parity}");
                        ok = false;
                    }
                    parities.push(parity);
                    decodes.push(decoded);
                }
                let mut times = vec![Vec::new(); ids.len()];
                // the instruction set each decoder says it used
                let mut levels = vec!["-".to_string(); ids.len()];
                let mut peaks = vec![0.0_f64; ids.len()];
                let mut mins = vec![f64::INFINITY; ids.len()];
                let mut megabytes = vec![f64::NAN; ids.len()];
                // the decoders that failed while timed
                let mut broken = vec![false; ids.len()];
                for round in 0..rounds {
                    for k in 0..ids.len() {
                        let at = (round + k) % ids.len();
                        let (id, cap, command) = &ids[at];
                        let line = if let Some(command) = command {
                            external_time(command, &kept_paths, &reps, reduce)
                        } else {
                            let mut child = Command::new(&exe);
                            child.args(["time", "--decoder", id, "--reps", &reps, "--dir", dir]);
                            child.args(["--reduce", &reduce.to_string()]);
                            match cap {
                                Some(cap) => child.env("LAMELLE_J2K_SIMD", cap),
                                None => child.env_remove("LAMELLE_J2K_SIMD"),
                            };
                            let output = child.output()?;
                            if !output.status.success() {
                                Err(Error::from(
                                    String::from_utf8_lossy(&output.stderr).into_owned(),
                                ))
                            } else {
                                Ok(String::from_utf8(output.stdout)?)
                            }
                        };
                        let line = match line {
                            Ok(line) => line,
                            Err(error) => {
                                eprintln!("{name} {id}: round {round} failed: {error}");
                                broken[at] = true;
                                continue;
                            }
                        };
                        if let Some(level) = line.split_whitespace().nth(5) {
                            levels[at] = level.into();
                        }
                        let values: Vec<f64> = line
                            .split_whitespace()
                            .map(|it| it.parse::<f64>().unwrap_or(f64::NAN))
                            .collect();
                        let count = values
                            .get(3)
                            .copied()
                            .filter(|it| *it > 0.0)
                            .unwrap_or(f64::NAN);
                        let ms = values.first().copied().unwrap_or(f64::NAN);
                        peaks[at] = peaks[at].max(values.get(2).copied().unwrap_or(f64::NAN));
                        mins[at] = mins[at].min(values.get(1).copied().unwrap_or(f64::NAN) / count);
                        // output megabytes per second of the pass
                        megabytes[at] = values.get(4).copied().unwrap_or(f64::NAN) / 1e3 / ms;
                        times[at].push(ms / count);
                    }
                }
                for (at, (id, ..)) in ids.iter().enumerate() {
                    if !broken[at] {
                        continue;
                    }
                    times[at].clear();
                    if parities[at] == "same" {
                        parities[at] = "timing failed".into();
                    }
                    if id.starts_with("lamelle-j2k") || id.starts_with("ycbcr-lamelle") {
                        eprintln!("{name} r{reduce} {id}: timing failed");
                        ok = false;
                    }
                }
                let times_by_round = times.clone();
                let medians: Vec<f64> = times.iter_mut().map(|it| median(it)).collect();
                // an external prints no output size: the reference's, of the files it decodes
                let sizes: Vec<f64> = reference.iter().map(|it| it.len() as f64 / 1e6).collect();
                let mb = sizes.iter().sum();
                for (at, (_, _, command)) in ids.iter().enumerate() {
                    if broken[at] {
                        megabytes[at] = f64::NAN;
                    } else if command.is_some() {
                        let (decoded, decoded_mb) = of_decoded(&sizes, &decodes[at]);
                        megabytes[at] = decoded_mb / decoded as f64 * 1e3 / medians[at];
                    }
                }
                // the first j2k and the first OpenJPEG, native or external
                let first = |name: &str| ids.iter().position(|(id, ..)| lib(id) == name);
                let (j2k_at, opj_at) = (first("j2k"), first("openjpeg"));
                for (at, (id, _, command)) in ids.iter().enumerate() {
                    let (decoded, decoded_mb) = of_decoded(&sizes, &decodes[at]);
                    let x_j2k = ratio(j2k_at, at, &decodes, &medians);
                    let x_opj = ratio(opj_at, at, &decodes, &medians);
                    rows.push(row(&Row {
                        id,
                        command: command.is_some(),
                        cpu: &cpu,
                        level: &levels[at],
                        corpus: name,
                        scenario: &format!("{} {platform}", fraction(reduce)),
                        files: data.len(),
                        mb,
                        decoded,
                        decoded_mb,
                        per_file: medians[at],
                        ratio: x_j2k,
                        peak: peaks[at],
                        rounds: &times_by_round[at],
                        pixels: &parities[at],
                    }));
                    writeln!(
                        cells,
                        "{name}\t{}\t{id}\t{reduce}\t{:.4}\t{:.4}\t{:.1}\t{:.1}\t{}",
                        data.len(),
                        medians[at],
                        mins[at],
                        peaks[at],
                        megabytes[at],
                        parities[at]
                    )?;
                    writeln!(
                        table,
                        "| {name} ({}) | {reduce} | {id} | {:.3} | {:.0} | {:.2} | {:.2} | {} |",
                        data.len(),
                        medians[at],
                        megabytes[at],
                        x_j2k,
                        x_opj,
                        parities[at]
                    )?;
                }
            }
        }
        std::fs::write(out.join("cells.tsv"), cells)?;
        std::fs::write(out.join("results.md"), &table)?;
        let meta = format!(
            r#"{{"arch":"{}","os":"{}","cpu":"{}","rounds":{rounds},"reps":{reps},"flags":"{}"}}"#,
            std::env::consts::ARCH,
            std::env::consts::OS,
            cpu_model().replace('"', ""),
            flags.replace('"', ""),
        );
        // what the site reads (bench/pages/, bench/ci/pages.py)
        let summary = format!(
            "{{\"meta\":{meta},\"rows\":[\n{}\n],\"verify\":[]}}\n",
            rows.join(",\n")
        );
        std::fs::write(out.join("summary.json"), summary)?;
        std::fs::write(out.join("results.jsonl"), rows.join("\n") + "\n")?;
        print!("{table}");
        Ok(ok)
    }

    /// A cell of the run, for one decoder.
    struct Row<'a> {
        id: &'a str,
        cpu: &'a str,
        level: &'a str,
        command: bool,
        corpus: &'a str,
        scenario: &'a str,
        files: usize,
        mb: f64,
        /// The files the decoder decodes, and their output.
        decoded: usize,
        decoded_mb: f64,
        per_file: f64,
        ratio: f64,
        peak: f64,
        rounds: &'a [f64],
        pixels: &'a str,
    }

    /// The scale of `reduce` as a fraction, as the rows of the site name it.
    fn fraction(reduce: u8) -> String {
        format!("1/{}", 1_u32 << reduce)
    }

    fn json_number(value: f64) -> String {
        if value.is_finite() {
            format!("{value:.3}")
        } else {
            "null".into()
        }
    }

    /// The summary row of a cell, as the site reads it: the times are per file, the rounds' as a
    /// pass over the corpus.
    fn row(cell: &Row) -> String {
        let (lib, variant) = match cell.id.split_once('@') {
            Some((lib, variant)) => (lib, variant),
            None if cell.id == "lamelle-j2k-scalar" => ("lamelle-j2k", "scalar"),
            None if cell.id == AVX512 => ("lamelle-j2k", "avx512"),
            None if cell.id == "lamelle-j2k" && !cell.command => ("lamelle-j2k", "simd"),
            None => (cell.id, "plain"),
        };
        let head = format!(
            r#""lib":"{lib}","decoder":"{}","slide":"{}","scenario":"{}","storage":"mem","variant":"{variant}","cpu":"{}","level":"{}","threads":1,"pass":"warm""#,
            cell.id, cell.corpus, cell.scenario, cell.cpu, cell.level
        );
        let check = cell.pixels.replace('"', "");
        if !cell.per_file.is_finite() {
            return format!(r#"{{{head},"status":"failed","pixels":"{check}"}}"#);
        }
        let files = cell.files as f64;
        let rounds = cell
            .rounds
            .iter()
            .map(|it| format!("{:.3}", it * files))
            .collect::<Vec<_>>()
            .join(",");
        // an external's peak memory is not measured (0 here)
        let peak = if cell.command || cell.peak == 0.0 {
            f64::NAN
        } else {
            cell.peak
        };
        format!(
            r#"{{{head},"status":"ok","tiles":{},"decoded":{},"mb":{:.3},"corpus_ms":{:.3},"ms_per_tile":{:.4},"mb_per_s":{:.1},"x_vs_j2k":{},"rss_peak_mib":{},"rounds_ms":[{rounds}],"pixels":"{check}"}}"#,
            cell.files,
            cell.decoded,
            cell.mb,
            cell.per_file * files,
            cell.per_file,
            cell.decoded_mb / cell.decoded as f64 / cell.per_file * 1e3,
            json_number(cell.ratio),
            json_number(peak),
        )
    }

    fn external_time(
        command: &str,
        files: &[PathBuf],
        reps: &str,
        reduce: u8,
    ) -> Result<String, Error> {
        let output = Command::new("sh")
            .arg("-c")
            .arg(format!("{command} \"$@\""))
            .arg("external")
            .args(["-reps", reps, "-reduce", &reduce.to_string()])
            .args(files)
            .output()?;
        let text = String::from_utf8(output.stdout)?;
        let ms: f64 = text
            .lines()
            .find_map(|it| it.strip_prefix("median_ms="))
            .and_then(|it| it.trim().parse().ok())
            .ok_or_else(|| format!("{command}: no median_ms in {text}"))?;
        // `files=<n>`: the files the command decodes, when it skips some
        let count = text
            .lines()
            .find_map(|it| it.strip_prefix("files="))
            .and_then(|it| it.trim().parse().ok())
            .unwrap_or(files.len());
        // `level=<level>`: the instruction set, if the command says it
        let level = text
            .lines()
            .find_map(|it| it.strip_prefix("level="))
            .map_or("-", str::trim);
        Ok(format!("{ms} {ms} NaN {count} NaN {level}"))
    }

    fn external_parity(
        command: &str,
        files: &[PathBuf],
        reference: &[Vec<u8>],
        reduce: u8,
    ) -> Result<(String, Vec<bool>), Error> {
        let output = Command::new("sh")
            .arg("-c")
            .arg(format!("{command} \"$@\""))
            .arg("external")
            .args(["-fnv", "-reduce", &reduce.to_string()])
            .args(files)
            .output()?;
        let text = String::from_utf8(output.stdout)?;
        let hashes: Vec<&str> = text.lines().collect();
        // a file without a line differs; `failed`: refused
        let decoded: Vec<bool> = (0..reference.len())
            .map(|at| hashes.get(at).is_none_or(|hash| hash.trim() != "failed"))
            .collect();
        let refused = decoded.iter().filter(|ok| !**ok).count();
        let differ = reference
            .iter()
            .enumerate()
            .filter(|&(at, samples)| {
                decoded[at]
                    && hashes
                        .get(at)
                        .is_none_or(|hash| format!("{:016x}", fnv1a64(samples)) != hash.trim())
            })
            .count();
        let text = if differ == 0 && refused == 0 {
            "same".into()
        } else {
            format!("{differ} differ from j2k, {refused} refused")
        };
        Ok((text, decoded))
    }

    /// The number of files a decoder decodes, and their total of `sizes`.
    fn of_decoded(sizes: &[f64], decoded: &[bool]) -> (usize, f64) {
        let of: Vec<f64> = sizes
            .iter()
            .zip(decoded)
            .filter_map(|(&size, &ok)| ok.then_some(size))
            .collect();
        (of.len(), of.iter().sum())
    }

    /// The time of decoder `reference` over that of decoder `at`, if both decode the same files;
    /// NaN otherwise.
    fn ratio(reference: Option<usize>, at: usize, decodes: &[Vec<bool>], medians: &[f64]) -> f64 {
        reference
            .filter(|&it| decodes[it] == decodes[at])
            .map_or(f64::NAN, |it| medians[it] / medians[at])
    }

    fn cpu_model() -> String {
        let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        info.lines()
            .find(|it| it.starts_with("model name") || it.starts_with("CPU part"))
            .and_then(|it| it.split(':').nth(1))
            .map_or_else(|| "unknown".into(), |it| it.trim().to_string())
    }
}
