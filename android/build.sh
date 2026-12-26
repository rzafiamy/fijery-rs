#!/usr/bin/env bash
# Builds libfijery.so (JNI) and the `fijery` command line for arm64-v8a, Android 10+. Needs ANDROID_NDK_HOME
# and `rustup target add aarch64-linux-android`. The CPU must have dotprod and fp16 (ARMv8.2, about 2018 on).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ANDROID_NDK_HOME:?set it to the NDK directory}"
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER; CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$(ls "$ANDROID_NDK_HOME"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android29-clang | head -1)
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-Ctarget-feature=+dotprod,+fp16 -Clink-arg=-Wl,-z,max-page-size=16384"
cargo build --release --locked --target aarch64-linux-android
ls -l target/aarch64-linux-android/release/{fijery,libfijery.so}
