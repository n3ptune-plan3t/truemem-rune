use std::time::Duration;
use truemem_rune::truemem::*;
use truemem_rune::*;

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let (cli, rune_args) = parse_args(&raw_args);

    if let Some((a, b)) = cli.vs.as_ref() {
        print_vs(&cli, a, b);
        return;
    }

    if cli.once {
        print_once(&cli);
        return;
    }

    build_app(cli, rune_args).run();
}
