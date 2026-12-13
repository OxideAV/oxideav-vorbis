# oxideav-vorbis

[![CI](https://github.com/OxideAV/oxideav-vorbis/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-vorbis/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-vorbis.svg)](https://crates.io/crates/oxideav-vorbis) [![docs.rs](https://docs.rs/oxideav-vorbis/badge.svg)](https://docs.rs/oxideav-vorbis) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust Vorbis I audio codec for the
[oxideav](https://github.com/OxideAV/oxideav-workspace) framework.
Clean-room implementation against the Vorbis I Specification
(Xiph.Org) and the corpus traces under `docs/audio/vorbis/`.

[Engineering notes](ENGINEERING.md) cover packet decoding, encoder decisions, Ogg carriage and quality measurements.

## Decode Ogg Vorbis

For a file with a single logical Vorbis stream, `decode_ogg_to_pcm`
returns one floating-point PCM vector per channel and applies the final
granule trim. Use `encode_pcm_to_ogg` with a `StreamEncoderConfig` for
the reverse direction.

```toml
[dependencies]
oxideav-vorbis = "0.0.13"
```

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read("music.ogg")?;
    let audio = oxideav_vorbis::decode_ogg_to_pcm(&bytes)?;
    println!("{} channels at {} Hz", audio.channels, audio.sample_rate);
    Ok(())
}
```

## Limitations

Encoder quality settings can produce different bitrates across source
materials. Wideband noise is particularly sensitive to the coded-band
limit, and an average-bitrate search can require up to fifteen encodes.
See [encoder measurements and known gaps](ENGINEERING.md).

## Clean-room provenance

The implementation is derived entirely from the Vorbis I Specification
PDF and the OxideAV clean-room companion documents and corpus traces
under `docs/audio/vorbis/`. No third-party Vorbis implementation has
been consulted at any stage. The crate's prior implementation was
retired under the workspace clean-room policy and rebuilt from a
`NotImplemented` scaffold.

## License

MIT. See `LICENSE`.
