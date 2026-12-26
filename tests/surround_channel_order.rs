//! The registry adapters speak the framework's channel order
//! (`ChannelLayout::positions`); the bitstream keeps the Vorbis I
//! §4.3.9 one, where the centre is second and the LFE last.

use oxideav_core::{
    AudioFrame, ChannelLayout, ChannelPosition, CodecId, CodecParameters, Error, Frame, Packet,
    SampleFormat,
};
use oxideav_vorbis::channel_order::{Speaker, speaker_layout};
use oxideav_vorbis::{make_decoder, make_encoder};

const RATE: u32 = 48_000;
const SAMPLES: usize = 4_096;

/// The tone of a speaker, so that a channel can be recognised after the
/// round trip.
fn tone(position: ChannelPosition) -> f32 {
    use ChannelPosition::*;
    match position {
        FrontLeft => 300.0,
        FrontRight => 500.0,
        FrontCenter => 700.0,
        LowFrequency => 60.0,
        SideLeft => 1_100.0,
        SideRight => 1_300.0,
        BackCenter => 1_500.0,
        BackLeft => 1_700.0,
        BackRight => 1_900.0,
        other => panic!("no tone for {other:?}"),
    }
}

fn sine(hz: f32) -> Vec<f32> {
    (0..SAMPLES)
        .map(|i| 0.3 * (std::f32::consts::TAU * hz * i as f32 / RATE as f32).sin())
        .collect()
}

/// How much of `pcm` is the tone `hz` (0 to 1).
fn share(pcm: &[f32], hz: f32) -> f32 {
    let (mut re, mut im, mut energy) = (0f32, 0f32, 0f32);
    for (i, &v) in pcm.iter().enumerate() {
        let phase = std::f32::consts::TAU * hz * i as f32 / RATE as f32;
        re += v * phase.cos();
        im += v * phase.sin();
        energy += v * v;
    }
    2.0 * (re * re + im * im) / (energy * pcm.len() as f32)
}

fn encode(channels: u16) -> Vec<Packet> {
    let mut params = CodecParameters::audio(CodecId::new("vorbis"));
    params.sample_rate = Some(RATE);
    params.channels = Some(channels);
    let mut enc = make_encoder(&params).expect("encoder");
    let positions = ChannelLayout::from_count(channels).positions();
    enc.send_frame(&Frame::Audio(AudioFrame {
        samples: SAMPLES as u32,
        pts: Some(0),
        data: positions
            .iter()
            .map(|&p| sine(tone(p)).iter().flat_map(|v| v.to_le_bytes()).collect())
            .collect(),
    }))
    .expect("frame");
    enc.flush().expect("flush");
    std::iter::from_fn(|| enc.receive_packet().ok()).collect()
}

/// Decoded planes of one stream, in the order the decoder delivers.
fn decode(packets: &[Packet], channels: u16) -> Vec<Vec<f32>> {
    let mut dec = make_decoder(&CodecParameters::audio(CodecId::new("vorbis"))).expect("decoder");
    let mut planes = vec![Vec::new(); usize::from(channels)];
    for packet in packets {
        dec.send_packet(packet).expect("packet");
        loop {
            match dec.receive_frame() {
                Ok(Frame::Audio(a)) => {
                    for (plane, bytes) in planes.iter_mut().zip(&a.data) {
                        plane.extend(
                            bytes
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                        );
                    }
                }
                Ok(other) => panic!("unexpected {other:?}"),
                Err(Error::NeedMore) => break,
                Err(e) => panic!("receive_frame: {e}"),
            }
        }
    }
    let shape = dec.output_params().expect("known from the headers");
    assert_eq!(
        shape.channel_layout,
        Some(ChannelLayout::from_count(channels))
    );
    assert_eq!(shape.channels, Some(channels));
    assert_eq!(shape.sample_rate, Some(RATE));
    assert_eq!(shape.sample_format, Some(SampleFormat::F32P));
    planes
}

#[test]
fn every_speaker_keeps_its_sound_through_the_registry_codec() {
    for channels in 3..=8 {
        let planes = decode(&encode(channels), channels);
        let positions = ChannelLayout::from_count(channels).positions();
        for (plane, &position) in planes.iter().zip(positions) {
            let share = share(plane, tone(position));
            assert!(share > 0.8, "{channels} channels, {position:?}: {share}");
        }
    }
}

/// The stream itself follows §4.3.9, so that other decoders agree.
#[test]
fn the_coded_order_is_the_vorbis_one() {
    use oxideav_vorbis::audio::AudioDecoderState;
    use oxideav_vorbis::identification::parse_identification_header;
    use oxideav_vorbis::setup::parse_setup_header;
    use oxideav_vorbis::streaming::{StreamingDecoder, StreamingFrame};

    let packets = encode(6);
    let id = parse_identification_header(&packets[0].data).expect("identification");
    let setup = parse_setup_header(&packets[2].data, 6).expect("setup");
    let state = AudioDecoderState::new(&setup).expect("state");
    let mut streaming =
        StreamingDecoder::new(6, id.blocksize_0 as usize, id.blocksize_1 as usize, 1.0);
    let mut coded = vec![Vec::new(); 6];
    for packet in &packets[3..] {
        let mut reader = oxideav_core::bits::BitReaderLsb::new(&packet.data);
        if let StreamingFrame::Pcm {
            per_channel_pcm, ..
        } = streaming
            .push_packet(&mut reader, &setup, &state)
            .expect("audio")
        {
            for (all, row) in coded.iter_mut().zip(per_channel_pcm) {
                all.extend(row);
            }
        }
    }
    for (pcm, &speaker) in coded.iter().zip(speaker_layout(6).expect("5.1")) {
        let position = match speaker {
            Speaker::FrontLeft => ChannelPosition::FrontLeft,
            Speaker::FrontCenter => ChannelPosition::FrontCenter,
            Speaker::FrontRight => ChannelPosition::FrontRight,
            Speaker::RearLeft => ChannelPosition::SideLeft,
            Speaker::RearRight => ChannelPosition::SideRight,
            Speaker::Lfe => ChannelPosition::LowFrequency,
            other => panic!("{other:?} is not in 5.1"),
        };
        let share = share(pcm, tone(position));
        assert!(share > 0.8, "{speaker:?}: {share}");
    }
}
