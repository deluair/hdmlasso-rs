use hdmlasso_core::*;
use std::{env, fs, io::BufRead};
fn libsvm() -> CliResult<(Csc, Vec<f64>)> {
    let mut y = vec![];
    let mut cols: Vec<Vec<(usize, f64)>> = vec![];
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let mut parts = line.split_whitespace();
        let Some(label) = parts.next() else { continue };
        y.push(label.parse()?);
        for pair in parts {
            let (j, v) = pair.split_once(':').ok_or("expected index:value")?;
            let j: usize = j.parse()?;
            if j == 0 {
                return Err("indices start at 1".into());
            }
            if cols.len() < j {
                cols.resize_with(j, Vec::new)
            }
            cols[j - 1].push((y.len() - 1, v.parse()?))
        }
    }
    let (mut ptr, mut row, mut val) = (vec![0], vec![], vec![]);
    for c in cols {
        for (i, v) in c {
            row.push(i);
            val.push(v)
        }
        ptr.push(row.len())
    }
    let x = Csc::new(y.len(), ptr, row, val)?;
    Ok((x, y))
}
type CliResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn variance(s: &str) -> CliResult<Variance> {
    use Variance::*;
    Ok(match s {
        "hc0" => Hc0,
        "hc1" => Hc1,
        "hc2" => Hc2,
        "hc3" => Hc3,
        "cr0" => Cr0,
        "crv1" => Crv1,
        "crv2" => Crv2,
        "crv3" => Crv3,
        _ if s.starts_with("hac:") => Hac(s[4..].parse()?),
        _ if s.starts_with("bootstrap:") => Bootstrap {
            draws: s[10..].parse()?,
            seed: 42,
        },
        _ => return Err("unknown covariance".into()),
    })
}
fn run() -> CliResult<()> {
    let all: Vec<_> = env::args().skip(1).collect();
    let (file, args) = if all.first().is_some_and(|s| s == "--table") && all.len() >= 7 {
        (Some(&all[1..4]), &all[4..])
    } else {
        (None, &all[..])
    };
    if !(args.len() == 3 || (args.len() == 4 && args[0] == "pdslasso")) {
        return Err("usage: hdmlasso [--table FILE.csv|FILE.json Y X1,X2,...] FAMILY PENALTY LAMBDAS | rlasso - CLUSTER | pdslasso TREATMENT CLUSTER [COVARIANCE] | debias LAMBDA,NODE_LAMBDA,DRAWS CLUSTER".into());
    }
    let inference = matches!(args[0].as_str(), "rlasso" | "pdslasso" | "debias");
    let mut fields = std::collections::HashMap::new();
    let (x, y) = if let Some(input) = file {
        let mut names = vec![input[1].as_str()];
        names.extend(input[2].split(','));
        let width = names.len();
        if args[0] == "pdslasso" {
            names.push(&args[1]);
        }
        if inference && args[2] != "-" {
            names.push(&args[2]);
        }
        if let Some(time) = args[0].strip_prefix("cox:") {
            names.push(time);
        }
        let reader = std::io::BufReader::new(fs::File::open(&input[0])?);
        let mut table = if input[0].ends_with(".json") {
            Table::json(reader, &names)?
        } else {
            Table::csv(reader, &names)?
        };
        eprintln!("used={} dropped={}", table.columns[0].len(), table.dropped);
        fields.extend(
            names[width..]
                .iter()
                .copied()
                .zip(table.columns.drain(width..)),
        );
        (
            Csc::columns(&table.columns[1..])?,
            table.columns.swap_remove(0),
        )
    } else {
        libsvm()?
    };
    let numbers = |file: &str| -> std::result::Result<Vec<f64>, Box<dyn std::error::Error>> {
        Ok(fs::read_to_string(file)?
            .split_whitespace()
            .map(str::parse)
            .collect::<std::result::Result<_, _>>()?)
    };
    if inference {
        let clusters = if args[2] == "-" {
            None
        } else if let Some(ids) = fields.get(args[2].as_str()) {
            if ids
                .iter()
                .any(|v| v.fract() != 0. || *v < 0. || *v > 9007199254740991.)
            {
                return Err("expected nonnegative integer cluster IDs".into());
            }
            Some(ids.iter().map(|v| *v as usize).collect())
        } else {
            Some(
                fs::read_to_string(&args[2])?
                    .split_whitespace()
                    .map(str::parse)
                    .collect::<std::result::Result<Vec<usize>, _>>()?,
            )
        };
        let c = clusters.as_deref();
        match args[0].as_str() {
            "rlasso" => {
                if args[1] != "-" {
                    return Err("rlasso expects - for its second argument".into());
                }
                let r = rlasso(&x, &y, c, Rigorous::default())?;
                println!("feature,beta,loading");
                println!("0,{},", r.intercept);
                for (j, (b, w)) in r.beta.iter().zip(r.loadings).enumerate() {
                    println!("{},{b},{w}", j + 1)
                }
            }
            "pdslasso" => {
                let d = match fields.remove(args[1].as_str()) {
                    Some(v) => v,
                    None => numbers(&args[1])?,
                };
                let r = if args.len() == 4 {
                    pdslasso_with(&x, &y, &d, c, Rigorous::default(), variance(&args[3])?)?
                } else {
                    pdslasso(&x, &y, &d, c, Rigorous::default())?
                };
                eprintln!(
                    "rank={} max_leverage={} treatment_ss={}",
                    r.rank, r.max_leverage, r.treatment_ss
                );
                println!("estimate,se,selected");
                println!(
                    "{},{},{}",
                    r.estimate,
                    r.se,
                    r.selected
                        .iter()
                        .map(|j| (j + 1).to_string())
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
            _ => {
                let parts = args[1].split(',').collect::<Vec<_>>();
                let [l, node, draws] = parts.as_slice() else {
                    return Err("expected lambda,node_lambda,draws".into());
                };
                let cfg = Inference {
                    lambda: l.parse()?,
                    precision: if let Some(mu) = node.strip_prefix("jm:") {
                        Precision::Jm(mu.parse()?)
                    } else {
                        Precision::Nodewise(node.parse()?)
                    },
                    alpha: 0.05,
                    draws: draws.parse()?,
                    seed: 42,
                    threads: std::thread::available_parallelism()?.get(),
                };
                let targets: Vec<_> = (0..x.shape().1).collect();
                let rows = debias(&x, &y, &targets, c, cfg)?;
                println!("feature,estimate,se,lower,upper,band_lower,band_upper");
                for r in rows {
                    let band = r
                        .simultaneous
                        .map_or(",".to_string(), |[l, h]| format!("{l},{h}"));
                    println!(
                        "{},{},{},{},{},{}",
                        r.target + 1,
                        r.estimate,
                        r.se,
                        r.marginal[0],
                        r.marginal[1],
                        band
                    )
                }
            }
        }
        return Ok(());
    }
    let times;
    let f = match args[0].as_str() {
        "gaussian" => Family::Gaussian,
        "binomial" => Family::Binomial,
        "poisson" => Family::Poisson,
        s if s.starts_with("cox:") => {
            times = match fields.remove(&s[4..]) {
                Some(v) => v,
                None => numbers(&s[4..])?,
            };
            Family::Cox(&times)
        }
        _ => return Err("unknown family".into()),
    };
    let weights;
    let ids: Vec<usize>;
    let p = match args[1].split(':').collect::<Vec<_>>().as_slice() {
        ["lasso"] => Penalty::Lasso,
        ["ridge"] => Penalty::Ridge,
        ["elastic", a] => Penalty::ElasticNet(a.parse()?),
        ["scad", a] => Penalty::Scad(a.parse()?),
        ["mcp", a] => Penalty::Mcp(a.parse()?),
        ["adaptive", file] => {
            weights = numbers(file)?;
            Penalty::Adaptive(&weights)
        }
        ["group", a, file] => {
            ids = fs::read_to_string(file)?
                .split_whitespace()
                .map(str::parse)
                .collect::<std::result::Result<_, _>>()?;
            Penalty::Group(&ids, a.parse()?)
        }
        _ => return Err("unknown penalty".into()),
    };
    let ls: Vec<f64> = args[2]
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    println!(
        "lambda,intercept,{}",
        (1..=x.shape().1)
            .map(|j| format!("b{j}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    for fit in path(
        &x,
        &y,
        f,
        p,
        &ls,
        Options {
            tolerance: std::env::var("HDMLASSO_TOL")
                .unwrap_or_else(|_| "1e-8".to_string())
                .parse()?,
            ..Options::default()
        },
    )? {
        print!("{},{}", fit.lambda, fit.intercept);
        for a in fit.beta {
            print!(",{a}")
        }
        println!()
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2)
    }
}
