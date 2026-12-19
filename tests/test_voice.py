"""Voice registry, bundle, audio, quality, and card contracts."""

import json
import math
import sys
import wave

import pytest

from agentquantix import voice


def _wav(path, *, seconds=0.25, rate=16_000, amplitude=0.25):
    frames = int(seconds * rate)
    samples = bytearray()
    for index in range(frames):
        value = int(amplitude * 32767 * math.sin(2 * math.pi * 440 * index / rate))
        samples.extend(value.to_bytes(2, "little", signed=True))
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(bytes(samples))


def _bundle(tmp_path, family="qwen3-tts", quant="Q4_K_M"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    backend = next(item for item in voice.BACKENDS if item.family == family)
    primary = tmp_path / f"model-{quant}.gguf"
    primary.write_bytes(b"primary")
    companion = tmp_path / "mmproj-Q8_0.gguf"
    companion.write_bytes(b"companion")
    return voice.VoiceBundle(
        backend=backend,
        primary=voice.BundleMember(primary, "primary", quant=quant),
        companions=(voice.BundleMember(companion, "mmproj", quant="Q8_0"),),
        source_repo="org/model", source_revision="abc", quant=quant)


def test_registry_splits_tts_and_asr_and_uses_native_quants():
    qwen = voice.backend_for("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    pocket = voice.backend_for("kyutai/pocket-tts")
    voxcpm = voice.backend_for("openbmb/VoxCPM2")
    higgs = voice.backend_for("bosonai/higgs-tts-3-4b")
    whisper = voice.backend_for("openai/whisper-small")

    assert qwen.track == pocket.track == voice.TTS
    assert qwen.runtime == pocket.runtime == "llama-tts"
    assert qwen.supported_quants == voice.TTS_QUANTS
    assert voxcpm.backend == higgs.backend == "audio.cpp"
    assert voxcpm.runtime == higgs.runtime == "audiocpp_cli"
    assert voxcpm.supported_quants == voice.AUDIOCPP_QUANTS
    assert higgs.supported_quants == voice.AUDIOCPP_QUANTS
    assert voxcpm.speaker_reference == "optional"
    assert higgs.speaker_reference == "optional"
    assert whisper.track == voice.ASR and whisper.runtime == "whisper-cli"
    assert whisper.model_format == "whisper-ggml-bin"
    assert whisper.supported_quants == voice.WHISPER_QUANTS
    assert voice.backend_for("ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF") is None
    assert voice.backend_for("ggerganov/whisper.cpp") is None
    assert voice.backend_for("Qwen/Qwen3-TTS-1.7B").backend == "audio.cpp"
    assert voice.advisory_catalog()["candidates"][0]["repo_id"] == (
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base")


def test_unknown_family_is_not_allowed_to_fall_through():
    allowed, reason, backend = voice.execution_gate("org/unknown-speech")
    assert not allowed and backend is None
    assert "model family" in reason and "catalog family" in reason

    allowed, reason, backend = voice.execution_gate("Qwen/Qwen3-TTS-1.7B")
    assert allowed and backend.backend == "audio.cpp"
    assert backend.family == "qwen3_tts"


def test_bundle_requires_companions_and_is_stable(tmp_path):
    bundle = _bundle(tmp_path)
    first = bundle.manifest()
    second = bundle.manifest()
    assert first == second
    assert first["format"] == 2
    assert [member["role"] for member in first["members"]] == ["primary", "mmproj"]
    assert len(first["members"][0]["sha256"]) == 64

    broken = voice.VoiceBundle(
        backend=bundle.backend, primary=bundle.primary, quant="Q4_K_M")
    with pytest.raises(voice.VoiceValidationError, match="mmproj"):
        broken.manifest()


def test_manifest_roundtrip_and_local_verification(tmp_path):
    bundle = _bundle(tmp_path)
    path = voice.write_manifest(bundle, tmp_path / "bundle.json")
    manifest = voice.load_manifest(path)
    assert voice.verify_manifest_files(manifest, tmp_path) == []
    bundle.primary.path.write_bytes(b"changed")
    assert "mismatch" in voice.verify_manifest_files(manifest, tmp_path)[0]


def test_remote_verification_checks_size_and_checksum(tmp_path):
    manifest = _bundle(tmp_path).manifest()
    remote = {member["path"]: {"bytes": member["bytes"],
                                "sha256": member["sha256"]}
              for member in manifest["members"]}
    assert voice.remote_bundle_problems(manifest, remote) == []
    remote.pop(manifest["members"][0]["path"])
    assert "missing" in voice.remote_bundle_problems(manifest, remote)[0]


def test_tts_commands_apply_family_requirements(tmp_path):
    qwen = _bundle(tmp_path / "qwen")
    command = voice.llama_tts_command(
        "llama-tts", qwen, "Hello", tmp_path / "out.wav", language="en")
    assert command[:3] == ["llama-tts", "-m", str(qwen.primary.path)]
    assert "-mm" in command and "--tts-lang" in command

    pocket_path = tmp_path / "pocket"
    pocket_path.mkdir()
    pocket = _bundle(pocket_path, family="pocket-tts")
    with pytest.raises(voice.VoiceValidationError, match="speaker"):
        voice.llama_tts_command("llama-tts", pocket, "Hi", tmp_path / "p.wav")


def test_audiocpp_tts_command_uses_catalog_family(tmp_path):
    backend = voice.backend_for("openbmb/VoxCPM2")
    primary = tmp_path / "voxcpm2-Q8_0.gguf"
    primary.write_bytes(b"model")
    bundle = voice.VoiceBundle(
        backend=backend,
        primary=voice.BundleMember(primary, "primary", quant="Q8_0"),
        quant="Q8_0")
    command = voice.tts_command(
        "audiocpp_cli", bundle, "Hello", tmp_path / "out.wav", language="en")
    assert command[:5] == [
        "audiocpp_cli", "--task", "tts", "--family", "voxcpm2"]
    assert "--model" in command and "--backend" in command
    assert command[command.index("--backend") + 1] == "best"

    chatterbox = voice.backend_for("ResembleAI/chatterbox")
    assert chatterbox.family == "chatterbox"
    assert chatterbox.supported_quants == voice.AUDIOCPP_QUANTS


def _breeze_tts_bundle(tmp_path):
    backend = next(item for item in voice.AUDIOCPP_BACKENDS
                   if item.family == "breeze_tts" and item.track == voice.TTS)
    primary = tmp_path / "breeze-tts.gguf"
    primary.write_bytes(b"model")
    return voice.VoiceBundle(
        backend=backend,
        primary=voice.BundleMember(primary, "primary", quant="Q8_0"),
        quant="Q8_0")


def test_audiocpp_tts_command_omits_undeclared_language(tmp_path, monkeypatch):
    bundle = _breeze_tts_bundle(tmp_path)
    monkeypatch.setattr(voice, "audio_cpp_catalog", lambda: {
        "registry": {"breeze_tts": voice.AUDIOCPP_SPEC_REGISTRY["breeze_tts"]}})

    command = voice.audiocpp_tts_command(
        "audiocpp_cli", bundle, "Hello", tmp_path / "out.wav",
        language="en", speaker=tmp_path / "speaker.wav")

    assert "--language" not in command
    assert command[command.index("--voice-ref") + 1] == str(
        tmp_path / "speaker.wav")


@pytest.mark.parametrize("scope", ["request", "session", "load"])
def test_audiocpp_tts_command_includes_declared_language(
        tmp_path, monkeypatch, scope):
    bundle = _breeze_tts_bundle(tmp_path)
    options = {name: ([{"name": "language"}] if name == scope else [])
               for name in ("request", "session", "load")}
    monkeypatch.setattr(voice, "audio_cpp_catalog", lambda: {
        "registry": {"breeze_tts": {"options": options}}})

    command = voice.audiocpp_tts_command(
        "audiocpp_cli", bundle, "Hello", tmp_path / "out.wav",
        language="en")

    assert command[command.index("--language") + 1] == "en"


def test_audiocpp_tts_command_keeps_language_when_catalog_is_unknown(
        tmp_path, monkeypatch):
    bundle = _breeze_tts_bundle(tmp_path)
    monkeypatch.setattr(voice, "audio_cpp_catalog", lambda: {"registry": {}})

    command = voice.audiocpp_tts_command(
        "audiocpp_cli", bundle, "Hello", tmp_path / "out.wav",
        language="en")

    assert command[command.index("--language") + 1] == "en"


def test_quant_availability_distinguishes_sources_from_packages(monkeypatch):
    voxcpm = voice.backend_for("openbmb/VoxCPM2")
    assert voice.available_quants(
        "openbmb/VoxCPM2", voxcpm) == voice.AUDIOCPP_QUANTS
    assert voice.available_quants(
        "audio.cpp:voxcpm2", voxcpm) == ("Q8_0", "BF16", "ORIG")

    whisper = voice.backend_for("openai/whisper-small")
    assert len(voice.available_quants("openai/whisper-small", whisper)) == 10
    assert "q2_k" in voice.WHISPER_QUANTS

    qwen = voice.backend_for("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    monkeypatch.setattr(
        voice.archsupport, "supported_quants",
        lambda *_args: {"Q4_K_M", "Q8_0", "F16", "NEW_QUANT"})
    assert voice.available_quants("Qwen/Qwen3-TTS-12Hz-1.7B-Base", qwen) == (
        "Q4_K_M", "Q8_0", "NEW_QUANT")


def test_audiocpp_registry_is_generated_from_the_complete_catalog():
    assert len(voice.AUDIOCPP_SPECS) >= 80
    assert voice.backend_for("Qwen/Qwen3-ASR-0.6B").family == "qwen3_asr"
    assert voice.backend_for("audio.cpp:fish_audio").family == "fish_audio"
    assert voice.backend_for(
        "org/custom-checkpoint", track=voice.TTS,
        family="kokoro_tts").family == "kokoro_tts"
    assert voice.backend_for(
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base", track=voice.TTS,
        family="qwen3_tts").backend == "audio.cpp"
    assert voice.backend_for("trklou/audio.cpp").family == "f5_tts"


@pytest.mark.parametrize("repo_id", [
    "meta-models/Muse-Glimmer-1.5-30B",
    "meta-models/Muse-Glimmer-1.5-30B/",
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Meta-Llama-3-8B",
    "Qwen/Qwen3-8B",
    "ibm-granite/granite-4.2-3b",
    "THUDM/glm-4-9b-chat",
    "zai-org/GLM-4.5-Air",
    "microsoft/Phi-4-mini-instruct",
    "deepseek-ai/DeepSeek-R1-0528-Preview",
    "nvidia/Nemotron-Mini-4B-Instruct",
    "MediaTek-Research/Breeze-7B-Instruct",
    "my-tts-org/higgs-3",
    "org/SomeModel-Mini",
    "org/SomeModel-Multilingual",
    "org/llama",
    "org/a",
    "org/",
])
def test_non_voice_repos_do_not_fuzzy_match_audio_cpp(repo_id):
    assert voice.backend_for(repo_id) is None


def test_fuzzy_match_keeps_voice_repos_and_explicit_track():
    assert voice.backend_for(
        "MahmoudAshraf/mms-300m-1130-forced-aligner"
    ).family == "mms_forced_aligner"
    assert voice.backend_for("OuteAI/Llama-OuteTTS-1.0-1B").family == "outetts"
    assert voice.backend_for("zai-org/GLM-TTS").family == "glm_tts"
    assert voice.backend_for("bosonai/higgs-tts-3-4b").family == "higgs_audio_tts"
    assert voice.backend_for("FunAudioLLM/CosyVoice2-0.5B") is None
    assert voice.backend_for(
        "FunAudioLLM/CosyVoice2-0.5B", track=voice.TTS
    ).family == "cosyvoice3"
    # Even with an explicit track, vendor-only tokens must not match.
    assert voice.backend_for(
        "meta-models/Muse-Glimmer-1.5-30B", track=voice.ALIGN
    ) is None
    assert voice.backend_for("Qwen/Qwen3-8B", track=voice.TTS) is None


def test_router_does_not_misclassify_meta_models_llm_as_voice():
    from agentquantix.tasks import route

    result = route(
        "meta-models/Muse-Glimmer-1.5-30B",
        metadata={
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "library_name": "transformers",
            "tags": ["transformers"],
        },
    )
    assert result.pipeline == "text"
    assert result.task == "text-generation"
    assert result.engine == "llama.cpp"
    assert result.family is None


def test_whisper_command_uses_separate_cli_and_output_file(tmp_path):
    command = voice.whisper_command(
        "whisper-cli", "model.bin", "input.wav", tmp_path / "transcript",
        language="en", vad=True)
    assert command[:5] == ["whisper-cli", "-m", "model.bin", "-f", "input.wav"]
    assert "--output-txt" in command and "--vad" in command


def test_audiocpp_asr_command_uses_catalog_family(tmp_path):
    backend = voice.backend_for("Qwen/Qwen3-ASR-0.6B")
    command = voice.audiocpp_asr_command(
        "audiocpp_cli", backend, "model.gguf", "input.wav",
        tmp_path / "transcript.txt", language="en")
    assert command[:5] == [
        "audiocpp_cli", "--task", "asr", "--family", "qwen3_asr"]
    assert "--text-out" in command and "--audio" in command
    assert command[command.index("--language") + 1] == "en"


def test_audiocpp_asr_omits_redundant_language_for_single_language_models(
        tmp_path):
    backend = voice.backend_for("audio.cpp:moonshine_asr")
    command = voice.audiocpp_asr_command(
        "audiocpp_cli", backend, "model.gguf", "input.wav",
        tmp_path / "transcript.txt", language="en")
    assert "--language" not in command


def test_tts_smoke_runs_inference_and_enforces_audio_contract(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path / "bundle")
    output = tmp_path / "generated.wav"

    def fake_run(command, *, output, timeout):
        _wav(output, seconds=1, rate=24_000)
        return {"command": command, "elapsed_seconds": 0.5,
                "first_output_seconds": 0.1, "stdout": ""}

    monkeypatch.setattr(voice, "run_checked", fake_run)
    result = voice.run_tts_smoke(
        "llama-tts", bundle, "Hello from the smoke test.", output,
        language="en")
    assert result["sample_rate"] == 24_000
    assert result["real_time_factor"] == pytest.approx(0.5)
    assert result["minutes_per_audio_hour"] == pytest.approx(30)


def test_cjk_tts_duration_uses_character_count_not_whitespace(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path / "cjk")
    output = tmp_path / "chinese.wav"

    def fake_run(command, *, output, timeout):
        _wav(output, seconds=4.48, rate=24_000)
        return {"command": command, "elapsed_seconds": 1.0,
                "first_output_seconds": 0.2, "stdout": ""}

    monkeypatch.setattr(voice, "run_checked", fake_run)
    result = voice.run_tts_smoke(
        "llama-tts", bundle, "你好，这是一个语音合成测试。", output,
        language="zh")
    assert result["seconds"] == pytest.approx(4.48, abs=0.001)


def test_asr_smoke_runs_inference_and_scores_transcript(tmp_path, monkeypatch):
    audio = tmp_path / "input.wav"
    _wav(audio, seconds=1, rate=16_000)
    prefix = tmp_path / "transcript"

    def fake_run(command, *, timeout):
        (tmp_path / "transcript.txt").write_text(
            "hello deterministic audio\n", encoding="utf-8")
        return {"command": command, "elapsed_seconds": 0.25,
                "first_output_seconds": 0.25, "stdout": ""}

    monkeypatch.setattr(voice, "run_checked", fake_run)
    result = voice.run_asr_smoke(
        "whisper-cli", "model.bin", audio, "hello deterministic audio",
        prefix, language="en")
    assert result["wer"] == 0
    assert result["audio_seconds_per_second"] == pytest.approx(4)


def test_run_checked_echoes_and_captures_merged_output(capsys):
    command = [
        sys.executable, "-c",
        "import sys,time; print('first line', flush=True); time.sleep(0.05); "
        "print('second line', file=sys.stderr, flush=True)",
    ]
    result = voice.run_checked(command)
    captured = capsys.readouterr()

    assert captured.out == ""
    assert captured.err == "first line\nsecond line\n"
    assert result["stdout"] == captured.err
    assert result["command"] == command
    assert set(result) == {
        "command", "elapsed_seconds", "first_output_seconds", "stdout"}


def test_run_checked_nonzero_error_uses_last_output_line(capsys):
    command = [
        sys.executable, "-c",
        "import sys; print('first line', flush=True); "
        "print('last line', file=sys.stderr, flush=True); sys.exit(7)",
    ]

    with pytest.raises(
            voice.VoiceValidationError,
            match="runtime inference failed: last line"):
        voice.run_checked(command)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "first line\nlast line\n"


def test_run_checked_timeout_raises_and_echoes_to_stderr(capsys):
    command = [
        sys.executable, "-c",
        "import time; print('started', flush=True); time.sleep(5)",
    ]

    with pytest.raises(
            voice.VoiceValidationError,
            match="runtime timed out after 0.1 seconds"):
        voice.run_checked(command, timeout=0.1)

    captured = capsys.readouterr()
    assert captured.out == ""


def test_audio_gate_accepts_signal_and_rejects_silence_and_clipping(tmp_path):
    good = tmp_path / "good.wav"
    _wav(good)
    facts = voice.validate_tts_audio(good)
    assert facts["sample_rate"] == 16_000
    assert facts["silence_ratio"] < 0.1

    silence = tmp_path / "silence.wav"
    _wav(silence, amplitude=0)
    with pytest.raises(voice.VoiceValidationError, match="silent"):
        voice.validate_tts_audio(silence)

    clipped = tmp_path / "clipped.wav"
    with wave.open(str(clipped), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes((32767).to_bytes(2, "little", signed=True) * 4000)
    with pytest.raises(voice.VoiceValidationError, match="clipped"):
        voice.validate_tts_audio(clipped)


def test_tts_audio_is_resampled_to_whisper_contract(tmp_path):
    source, destination = tmp_path / "tts.wav", tmp_path / "asr.wav"
    _wav(source, seconds=1, rate=24_000)
    voice.resample_pcm16_wav(source, destination)
    facts = voice.inspect_wav(destination)
    assert facts["sample_rate"] == 16_000
    assert facts["sample_width"] == 2
    assert facts["channels"] == 1
    assert facts["seconds"] == pytest.approx(1, abs=0.001)


def test_wer_and_regression_gate_are_deterministic():
    assert voice.word_error_rate("Hello, world!", "hello world") == 0
    assert voice.word_error_rate("one two three", "one four three") == pytest.approx(1 / 3)
    # One wrong character is one edit, not a 50-100% sentence-level word edit.
    assert voice.word_error_rate("你好，这是一个语音合成测试。",
                                 "也好，这是一个语音合成测试。") == pytest.approx(1 / 12)
    assert voice.word_error_rate("これは音声合成のテストです。",
                                 "これは音声合声のテストです。") == pytest.approx(1 / 13)
    assert voice.asr_regression(0.14, 0.10, 0.05)["passed"]
    assert not voice.asr_regression(0.16, 0.10, 0.05)["passed"]


def test_human_review_is_explicit_and_machine_readable(tmp_path):
    path = voice.write_human_review(
        tmp_path / "review.json", quant="Q4_K_M", accepted=True,
        reviewer="Nithin", notes="Clear and correctly paced")
    review = json.loads(path.read_text(encoding="utf-8"))
    assert review["accepted"] is True and review["quant"] == "Q4_K_M"
    assert "artifacts" not in review
    assert "quality_cache_sha256" not in review
    with pytest.raises(voice.VoiceValidationError, match="reviewer"):
        voice.write_human_review(tmp_path / "bad.json", quant="Q8_0",
                                 accepted=True, reviewer="")


def test_voice_card_contains_runtime_files_quality_and_consent(tmp_path):
    bundle = _bundle(tmp_path)
    bundle = voice.VoiceBundle(**{
        **bundle.__dict__,
        "quality": {"roundtrip_wer": 0.1, "minutes_per_audio_hour": 25.0},
    })
    card = voice.render_model_card(bundle, "owner/model-GGUF", "apache-2.0")
    assert "llama-tts" in card
    assert "mmproj-Q8_0.gguf" in card
    assert "roundtrip WER/CER" in card
    assert "explicit, lawful consent" in card
    assert "24000 Hz" in card


def test_committed_asr_fixture_is_valid_16khz_pcm():
    from agentquantix import config
    fixture = config.VOICE_FIXTURES_DIR / "jfk.wav"
    facts = voice.inspect_wav(fixture)
    assert facts["sample_rate"] == 16_000
    assert facts["sample_width"] == 2
    assert facts["seconds"] > 5
