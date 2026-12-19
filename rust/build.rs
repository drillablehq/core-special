fn main() {
    println!("cargo:rerun-if-changed=csrc/core_special_rs_ffi.c");
    println!("cargo:rerun-if-changed=csrc/core_special.h");

    let mut build = cc::Build::new();
    build
        .file("csrc/core_special_rs_ffi.c")
        .include("csrc");

    let compiler = build.get_compiler();
    if compiler.is_like_msvc() {
        build.flag("/fp:strict").flag("/O2");
    } else {
        build
            .flag("-std=c99")
            .flag("-O3")
            .flag("-ffp-contract=off")
            .flag("-Wall")
            .flag("-Wextra")
            .flag("-Werror");
    }

    build.compile("core_special_c99");
}
