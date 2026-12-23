//! quotient_replay <file> [columns...]: times the quotient over a rebuilt BLAKE2s table, saved from a proof run
//! with P3GPU_DUMP_QUOTIENT=<file>, on random data of the same shapes, once for each group width given
//! (default 64). P3GPU_STATS=1 prints how the time splits.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(path) = args.get(1) else {
        eprintln!("usage: quotient_replay <file> [columns...]");
        std::process::exit(2);
    };
    let widths: Vec<usize> =
        if args.len() > 2 { args[2..].iter().map(|a| a.parse().expect("a column count")).collect() } else { vec![64] };
    let mut failed = false;
    for w in widths {
        match pq_gpu_prover::replay_b2_quotient(path, w) {
            Some(t) => println!("groups of at most {w} columns: {t:.3} s"),
            None => {
                println!("groups of at most {w} columns: failed");
                failed = true;
            }
        }
    }
    std::process::exit(failed as i32);
}
