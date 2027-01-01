import argparse
import os
import re
import subprocess
import requests
from pathlib import Path
from faster_whisper import WhisperModel

WORK = Path("work")
OUTPUT = Path("clips")
WORK.mkdir(exist_ok=True)
OUTPUT.mkdir(exist_ok=True)


def run(command):
    subprocess.run(command, check=True)


def download_video(url):
    if not url.startswith(("https://", "http://")):
        raise ValueError("A valid direct media URL is required.")

    path = WORK / "source.mp4"

    with requests.get(url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        size = 0

        with open(path, "wb") as file:
            for chunk in response.iter_content(1024 * 1024):
                if not chunk:
                    continue
                size += len(chunk)
                if size > 2 * 1024 * 1024 * 1024:
                    raise ValueError("Video exceeds the 2 GB limit.")
                file.write(chunk)

    return path


def get_duration(path):
    result = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path)
    ])
    return float(result.decode().strip())


def timestamp(seconds):
    milliseconds = int(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3600000)
    minutes, milliseconds = divmod(milliseconds, 60000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def transcribe(path):
    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(
        str(path),
        vad_filter=True
    )
    return [
        {
            "start": float(s.start),
            "end": float(s.end),
            "text": s.text.strip()
        }
        for s in segments
        if s.text.strip()
    ]


def choose_clips(segments, duration, count, clip_length):
    candidates = []

    for segment in segments:
        start = max(0, segment["start"])
        end = min(duration, start + clip_length)

        if end - start < 20:
            continue

        selected = [
            s for s in segments
            if s["start"] < end and s["end"] > start
        ]

        text = " ".join(s["text"] for s in selected)
        words = len(text.split())

        if words < 35:
            continue

        interesting = [
            "because", "important", "secret", "mistake",
            "problem", "learned", "why", "how", "truth",
            "remember", "believe", "never", "best"
        ]

        score = words + sum(
            8 for word in interesting
            if word in text.lower()
        )

        if "?" in text:
            score += 10

        if "!" in text:
            score += 5

        candidates.append((score, start, end))

    candidates.sort(reverse=True)
    chosen = []

    for score, start, end in candidates:
        overlaps = any(
            start < old_end and end > old_start
            for _, old_start, old_end in chosen
        )

        if not overlaps:
            chosen.append((score, start, end))

        if len(chosen) >= count:
            break

    return sorted(chosen, key=lambda item: item[1])


def create_subtitles(segments, start, end, filename):
    selected = [
        s for s in segments
        if s["start"] < end and s["end"] > start
    ]

    with open(filename, "w", encoding="utf-8") as file:
        for index, segment in enumerate(selected, 1):
            sub_start = max(0, segment["start"] - start)
            sub_end = min(end - start, segment["end"] - start)

            text = re.sub(r"\s+", " ", segment["text"]).strip()
            text = text.replace("-->", "—")

            file.write(
                f"{index}\n"
                f"{timestamp(sub_start)} --> {timestamp(sub_end)}\n"
                f"{text}\n\n"
            )


def render_clip(video, segments, start, end, number):
    subtitle = WORK / f"clip_{number}.srt"
    create_subtitles(
        segments, start, end, subtitle
    )

    output = OUTPUT / f"clip_{number}.mp4"

    subtitle_filter = (
        f"subtitles={subtitle.as_posix()}:"
        "force_style='FontSize=18,"
        "Outline=2,Shadow=1,"
        "Alignment=2,MarginV=55'"
    )

    video_filter = (
        "scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920,"
        + subtitle_filter
    )

    run([
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", str(video),
        "-t", str(end - start),
        "-vf", video_filter,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "24",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        str(output)
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--length", type=int, default=45)
    args = parser.parse_args()

    if not 1 <= args.count <= 10:
        raise ValueError("Clip count must be between 1 and 10.")

    if not 20 <= args.length <= 60:
        raise ValueError("Clip length must be between 20 and 60 seconds.")

    print("Downloading authorised media...")
    video = download_video(args.url)

    duration = get_duration(video)
    print(f"Video duration: {duration:.1f} seconds")

    if duration < 30:
        raise ValueError("Video is too short.")

    print("Transcribing with Whisper...")
    segments = transcribe(video)

    if not segments:
        raise ValueError("No speech was detected.")

    print("Selecting clip candidates...")
    clips = choose_clips(
        segments, duration, args.count, args.length
    )

    if not clips:
        raise ValueError("No suitable clips were found.")

    for number, (_, start, end) in enumerate(clips, 1):
        print(f"Rendering clip {number}: {start:.1f}s to {end:.1f}s")
        render_clip(video, segments, start, end, number)

    print(f"Finished. Created {len(clips)} clips.")


if __name__ == "__main__":
    main()
