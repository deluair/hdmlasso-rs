use hdmlasso_core::*;
use std::{env, fs, io::BufRead};
fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: hdmlasso rlasso|pdslasso|debias -|TREATMENT|LAMBDA,NODE_LAMBDA,DRAWS -|CLUSTERS < data.libsvm\n       hdmlasso gaussian|binomial|poisson|cox:TIMES lasso|ridge|elastic:A|scad:A|mcp:A|group:A:IDS|adaptive:WEIGHTS L1,L2,... < data.libsvm".into());
    }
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
    let numbers = |file: &str| -> std::result::Result<Vec<f64>, Box<dyn std::error::Error>> {
        Ok(fs::read_to_string(file)?
            .split_whitespace()
            .map(str::parse)
            .collect::<std::result::Result<_, _>>()?)
    };
    if matches!(args[0].as_str(), "rlasso" | "pdslasso" | "debias") {
        let clusters = if args[2] == "-" {
            None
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
                let d = numbers(&args[1])?;
                let r = pdslasso(&x, &y, &d, c, Rigorous::default())?;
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
                    precision: Precision::Nodewise(node.parse()?),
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
            times = numbers(&s[4..])?;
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
    for fit in path(&x, &y, f, p, &ls, Options::default())? {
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
