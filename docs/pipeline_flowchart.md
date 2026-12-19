# Automated Shorts Pipeline Flowchart

```mermaid
flowchart TD
    START([Daily trigger / run_daily.py]) --> LOCK{{"factory_lock + disk >= 6 GB"}}
    LOCK --> HANDOFF[Read state/daily_reviews/latest_handoff.json]
    HANDOFF --> RESUME{{"--list-unfinished<br/>Any unfinished episode?"}}
    RESUME -->|yes: oldest first| STAGE["Resume from resume_stage<br/>(post-Argon judge / lookdev / render / script)"]
    STAGE --> AUDIO
    RESUME -->|no| TOPIC["1. Topic selection<br/>topic_engine.py<br/>originality + title validation"]
    TOPIC -->|not original| TOPIC
    TOPIC --> FACT["2. Fact check<br/>fact_check.md"]
    FACT --> SCRIPT["3. Beat script.json<br/>80-105 words, visual_spec, pauses, Foley cues"]
    SCRIPT --> AUDIO["4. Audio-only pass<br/>voice_engine (MLX TTS) + sfx_engine<br/>Whisper word timings, captions"]
    AUDIO --> AUDQA{Delivery, pauses,<br/>sync OK?}
    AUDQA -->|no| SCRIPT
    AUDQA -->|yes| REFS["4b. Internet Refs & Dynamic Benchmarks<br/>--fetch-refs (+ --curate-benchmarks)<br/>reference_sheet.jpg + episode_benchmark_sheet.jpg"]
    REFS --> BRIEF["Design Translation Brief<br/>reference_brief.json: Tactile Diorama<br/>adaptation + anti-copy & benchmark audit (--audit-refs)"]
    BRIEF --> SCENE["5. Blender scene<br/>props_craft.py + assets_&lt;slug&gt;.py<br/>original sculpted meshes, beat_timings"]
    SCENE --> VALID["scene_validator.py<br/>raycast, frustum, proxy, emissive,<br/>anti-copy, ref brief & episode benchmark gates"]
    VALID -->|fail| SCENE
    VALID --> LOOKDEV["Lookdev stills per beat<br/>--audit-lookdev: exposure/flatness QA"]
    LOOKDEV -->|fail| SCENE
    LOOKDEV --> JUDGE1{"Fresh zack-parity-judge<br/>score >= 8.5, 0 mismatch, 0 vetoes"}
    JUDGE1 -->|REVISE: 1-2 minor fixes| SCENE
    JUDGE1 -->|REVISE: multi-domain| REMEDIATE["Parallel Subagents (<=3, flash_lite/flash)<br/>zack-script-audio-fixer / zack-asset-sculptor / zack-scene-camerawork"]
    REMEDIATE --> VALID
    JUDGE1 -->|PASS| RENDER["6. Zero-loss GPU/parallel render<br/>render_engine.py + colab_render_backend.py:<br/>1x compiled .blend -> Colab MCP GPU Vulkan (auto)<br/>with automatic local 3-worker M2 fallback @ 1080x1920 30fps"]
    RENDER --> MASTER["7. Mastering<br/>video_composer: -14.5 LUFS, captions, mix"]
    MASTER --> QA["qa_auditor: beat_sync, loudness, cuts, luma/contrast"]
    QA -->|fail| MASTER
    QA --> JUDGE2{Final judge verdict}
    JUDGE2 -->|REVISE| SCENE
    JUDGE2 -->|PASS| PUB["8. Publish<br/>YouTube Shorts + Instagram Reels"]
    PUB -->|upload fails| RETRY[retry_pending_youtube_uploads]
    RETRY --> PUB
    PUB --> HAND2[update_inter_episode_handoff]
    HAND2 --> ARCH["Archive to Google Drive<br/>keep only *_master.mp4 locally"]
    ARCH --> RECORD[record_episode in topics_history]
    RECORD --> GATE23{{"23:00 IST Trigger Gate<br/>--check-trigger: new upload OR<br/>significant YT/IG telemetry delta?"}}
    GATE23 -->|no| SKIP23["Skip Argon Council ($0)<br/>sync analytics JSON only"]
    GATE23 -->|yes| NIGHT["Nightly Argon Council<br/>bundle + 6-agent review"]
    NIGHT --> PATCH["upgrade_engine -> patch_gate.py"]
    PATCH --> HANDOFF
```
