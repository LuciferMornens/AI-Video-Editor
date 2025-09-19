# Project Brief: GLING Autonomous Editing Pipeline

## Overview
Automate professional-grade video edits by combining deterministic heuristics with GPT-5 review so creators get polished cuts, aligned audio, and supporting assets with minimal manual effort.

## Core Requirements
- Generate word-level transcripts and heuristic cut candidates (filler, silences, semantic detectors).
- Let GPT-5 refine, expand, or reject candidate windows while protecting audio/video integrity.
- Render final video with smooth audio transitions, validated loudness, and preserved sync.

## Goals
- Produce release-ready edits that avoid audible artifacts or mid-word cuts.
- Capture clean metadata (cut lists, QA, clean script, prompts) for every run.
- Maintain a modular codebase with comprehensive automated tests.

## Project Scope
In scope: transcription ingestion, heuristic detection, LLM refinement, ffmpeg rendering, QA metrics, CLI/test automation. Out of scope: UI for manual editing, cloud orchestration, publishing workflows.
