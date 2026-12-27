from __future__ import annotations
import base64, json, os, shutil, subprocess, tempfile
from pathlib import Path
import cv2
import streamlit as st

APP_DIR = Path(__file__).parent
OUT_DIR = APP_DIR / 'output'
WORK_DIR = APP_DIR / '.work_temp'
OUT_DIR.mkdir(exist_ok=True)
WORK_DIR.mkdir(exist_ok=True)


def remove_work_dir(path: str | Path | None):
    if not path:
        return
    candidate = Path(path).resolve()
    work_root = WORK_DIR.resolve()
    try:
        if candidate != work_root and work_root in candidate.parents:
            shutil.rmtree(candidate, ignore_errors=True)
    except (OSError, ValueError):
        pass


def clean_stale_work_dirs(max_age_hours: int = 24):
    import time
    cutoff = time.time() - max_age_hours * 3600
    for item in WORK_DIR.iterdir():
        try:
            if item.is_dir() and item.stat().st_mtime < cutoff:
                shutil.rmtree(item, ignore_errors=True)
            elif item.is_file() and item.stat().st_mtime < cutoff:
                item.unlink(missing_ok=True)
        except OSError:
            pass


clean_stale_work_dirs()

def probe_video(path: str) -> dict:
    if not shutil.which('ffprobe'):
        raise RuntimeError('ffprobe를 찾을 수 없습니다. FFmpeg를 설치하고 PATH에 추가해 주세요.')
    cmd = ['ffprobe','-v','error','-show_entries','format=duration:stream=codec_type,width,height,r_frame_rate','-of','json',path]
    data = json.loads(subprocess.check_output(cmd, text=True))
    video = next((s for s in data.get('streams',[]) if s.get('codec_type')=='video'), {})
    return {'duration': float(data.get('format',{}).get('duration',0)), 'width': video.get('width'), 'height': video.get('height'), 'fps': video.get('r_frame_rate')}

def sample_frames(path: str, duration: float, count: int = 12):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened(): raise RuntimeError('영상을 열 수 없습니다.')
    frames=[]
    for t in [duration*(i+0.5)/count for i in range(count)]:
        cap.set(cv2.CAP_PROP_POS_MSEC, t*1000)
        ok, frame = cap.read()
        if ok:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append((t, frame))
    cap.release()
    return frames


def format_time(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def analyze_video_with_api(source: str, api_key: str, work_dir: str):
    """Analyze sampled frames and transcribed original audio with the OpenAI API."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("OpenAI 패키지가 없습니다. requirements.txt 설치 후 다시 실행해 주세요.") from exc

    client = OpenAI(api_key=api_key)
    info = probe_video(source)
    duration = float(info["duration"])
    if duration <= 0:
        raise RuntimeError("영상 길이를 확인할 수 없습니다.")

    # Sample the complete timeline, not only the beginning or a few representative frames.
    interval = max(3.0, duration / 100.0)
    sample_times = []
    t = interval / 2
    while t < duration and len(sample_times) < 120:
        sample_times.append(t)
        t += interval

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError("영상 프레임을 읽을 수 없습니다.")
    image_parts = []
    preview_frames = []
    from PIL import Image
    import io
    for ts in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        preview_frames.append((ts, rgb))
        image = Image.fromarray(rgb)
        image.thumbnail((768, 768))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=65, optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        image_parts.append((ts, f"data:image/jpeg;base64,{encoded}"))
    cap.release()
    if not image_parts:
        raise RuntimeError("분석할 프레임을 추출하지 못했습니다.")

    # Extract the original game/voice audio and transcribe in bounded chunks.
    audio_dir = Path(work_dir) / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_path = audio_dir / "audio.mp3"
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-i", source, "-vn", "-ac", "1", "-ar", "16000",
               "-b:a", "48k", str(audio_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError("오디오 추출 실패: " + (proc.stderr or "")[-2000:])
    transcript_parts = []
    if audio_path.exists() and audio_path.stat().st_size:
        # 8-minute chunks stay comfortably below the transcription upload limit.
        chunk_seconds = 480
        chunk_count = max(1, int((duration + chunk_seconds - 1) // chunk_seconds))
        for idx in range(chunk_count):
            start = idx * chunk_seconds
            chunk_path = audio_dir / f"chunk_{idx:03d}.mp3"
            cmd = ["ffmpeg", "-y", "-ss", str(start), "-t", str(chunk_seconds),
                   "-i", str(audio_path), "-c", "copy", str(chunk_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0 or not chunk_path.exists() or chunk_path.stat().st_size == 0:
                continue
            with chunk_path.open("rb") as audio_file:
                transcription = client.audio.transcriptions.create(
                    model="gpt-transcribe", file=audio_file
                )
            text_value = getattr(transcription, "text", "")
            if text_value.strip():
                transcript_parts.append(
                    f"[{format_time(start)}–{format_time(min(duration, start + chunk_seconds))}] {text_value.strip()}"
                )
            chunk_path.unlink(missing_ok=True)
    transcript = "\n".join(transcript_parts) or "(음성 전사 결과 없음)"
    shutil.rmtree(audio_dir, ignore_errors=True)

    content = [{
        "type": "input_text",
        "text": (
            "당신은 FPS 게임 유튜브 영상의 전문 편집 분석가입니다. "
            "아래 타임스탬프가 붙은 영상 프레임은 영상 전체 시간축을 일정 간격으로 샘플링한 것입니다. "
            "프레임과 음성 전사 내용을 함께 보고 시간순으로 구간을 분할하세요. "
            "샘플 프레임만으로 확정할 수 없는 사건은 지어내지 말고 불확실성을 표시하세요. "
            "모든 구간은 겹치지 않게 시간순으로 배열하고, 영상 시작부터 끝까지 빠짐없이 덮으세요. "
            "너무 잘게 나누지 말고 장면의 목적/상황이 바뀌는 지점에서 나누세요. "
            "각 구간에 category(플레이 중심/예능 중심/복합), start_seconds, end_seconds, "
            "reason(판단 근거), evidence(화면/음성 근거), edit_direction(실행 가능한 편집 제안), "
            "edit_intensity(약/중/강), confidence(0~1)를 포함하세요. "
            "플레이 중심은 교전, 조준, 전술, 킬, 클러치, 긴장감 등 게임 플레이가 핵심인 경우입니다. "
            "예능 중심은 말실수, 반응, 웃긴 상황, 당황, 상대와의 상호작용, 반전 등 재미가 핵심인 경우입니다. "
            "복합은 두 요소가 함께 중요한 경우입니다. "
            "편집 방향은 자막/BGM을 추가하지 않고 원본 게임 음성 및 효과음을 유지하는 전제에서 작성하세요. "
            "플레이 구간은 불필요한 대기 축소, 교전 전후 맥락 보존, 핵심 순간 강조를 고려하고, "
            "예능 구간은 반응의 원인과 결과를 보존하고 웃음의 타이밍을 해치지 않도록 제안하세요. "
            "복합 구간은 상황에 따라 세부 구간 분할을 제안하세요. "
            "반드시 JSON 객체 {segments:[...], overall_summary:\"...\"}로만 답하세요.\n\n"
            f"영상 길이: {duration:.2f}초 ({format_time(duration)})\n"
            f"음성 전사:\n{transcript[:30000]}\n\n"
            "아래는 전체 영상에서 추출한 시간순 프레임입니다."
        )
    }]
    for ts, data_url in image_parts:
        content.append({"type": "input_text", "text": f"프레임 시각: {format_time(ts)} ({ts:.2f}초)"})
        content.append({"type": "input_image", "image_url": data_url, "detail": "low"})

    response = client.responses.create(
        model="gpt-6.3-astra",
        input=[{"role": "user", "content": content}],
        text={"format": {"type": "json_object"}},
        max_output_tokens=12000,
    )
    try:
        payload = json.loads(response.output_text)
    except Exception as exc:
        raise RuntimeError("AI 분석 결과를 JSON으로 해석하지 못했습니다. 다시 분석해 주세요.") from exc

    segments = payload.get("segments", [])
    normalized = []
    for seg in segments:
        try:
            start = max(0.0, min(duration, float(seg.get("start_seconds", 0))))
            end = max(0.0, min(duration, float(seg.get("end_seconds", 0))))
            if end <= start:
                continue
            category = seg.get("category", "복합")
            if category not in ("플레이 중심", "예능 중심", "복합", "검토 필요"):
                category = "복합"
            normalized.append({
                "start": round(start, 2), "end": round(end, 2),
                "style": category, "reason": str(seg.get("reason", "")),
                "evidence": str(seg.get("evidence", "")),
                "edit_direction": str(seg.get("edit_direction", "")),
                "intensity": str(seg.get("edit_intensity", "중")),
                "confidence": max(0.0, min(1.0, float(seg.get("confidence", 0.5)))),
            })
        except (TypeError, ValueError):
            continue
    normalized.sort(key=lambda x: x["start"])
    if not normalized:
        raise RuntimeError("AI가 유효한 편집 구간을 반환하지 않았습니다.")
    # Mark any timeline gaps as review-required instead of inventing a scene label.
    covered = []
    cursor = 0.0
    for seg in normalized:
        if seg["start"] > cursor + 0.5:
            covered.append({"start": round(cursor, 2), "end": round(seg["start"], 2), "style": "검토 필요",
                            "reason": "AI 분석 결과에서 이 시간대의 장면 분류가 누락되어 자동 판단을 보류했습니다.",
                            "evidence": "주변 구간의 분석 정보만으로 장면 내용을 단정하지 않았습니다.",
                            "edit_direction": "원본을 유지하고 해당 구간을 직접 확인한 뒤 분류를 지정하세요.",
                            "intensity": "약", "confidence": 0.0})
        covered.append(seg)
        cursor = max(cursor, seg["end"])
    if cursor < duration - 0.5:
        covered.append({"start": round(cursor, 2), "end": round(duration, 2), "style": "검토 필요",
                        "reason": "영상 끝부분의 분류가 AI 분석 결과에서 누락되어 자동 판단을 보류했습니다.",
                        "evidence": "마지막 분석 구간 이후의 근거가 부족합니다.",
                        "edit_direction": "원본을 유지하고 마지막 구간을 직접 확인한 뒤 분류를 지정하세요.",
                        "intensity": "약", "confidence": 0.0})
    normalized = covered
    return normalized, str(payload.get("overall_summary", "")), preview_frames, transcript


def render_preview(source: str, plan: list[dict], destination: str):
    """
    Render the approved time ranges as separate, timestamp-trimmed video segments.
    This avoids the invalid time-dependent scale expression used by the old renderer.
    Original segment order and original audio are retained; no music or subtitles are added.
    """
    info = probe_video(source)
    duration = float(info["duration"])
    width = int(info["width"])
    height = int(info["height"])
    if duration <= 0 or width <= 0 or height <= 0:
        raise RuntimeError("영상 길이 또는 해상도를 확인할 수 없습니다.")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg를 찾을 수 없습니다. FFmpeg 설치 및 PATH 설정을 확인해 주세요.")

    # Clamp and normalize the user's selected ranges.
    selected = []
    for seg in plan:
        style = seg.get("style", "기본 유지")
        if style not in ("플레이 중심", "예능형", "예능 중심", "복합"):
            continue
        start = max(0.0, min(duration, float(seg["start"])))
        end = max(0.0, min(duration, float(seg["end"])))
        if end > start:
            selected.append((start, end, style, seg.get("intensity", "중")))

    # Split at every edit boundary. For overlapping ranges, the stronger
    # entertainment treatment takes precedence over the gameplay treatment.
    boundaries = {0.0, duration}
    for start, end, _, _ in selected:
        boundaries.add(start)
        boundaries.add(end)
    points = sorted(boundaries)
    pieces = []
    for left, right in zip(points, points[1:]):
        if right - left < 0.01:
            continue
        mid = (left + right) / 2
        active = [(style, intensity) for start, end, style, intensity in selected if start <= mid < end]
        active_styles = [item[0] for item in active]
        style = ("예능 중심" if "예능 중심" in active_styles or "예능형" in active_styles
                 else ("플레이 중심" if "플레이 중심" in active_styles
                       else ("복합" if "복합" in active_styles else "기본 유지")))
        intensity = max((item[1] for item in active), key=lambda x: {"약": 0, "중": 1, "강": 2}.get(x, 1), default="중")
        pieces.append((left, right, style, intensity))

    if not pieces:
        raise RuntimeError("렌더링할 영상 구간을 만들지 못했습니다.")

    filters = []
    labels = []
    for i, (left, right, style, intensity) in enumerate(pieces):
        label = f"v{i}"
        # Each segment is independently trimmed, then timestamps are reset so
        # the concat filter can join them without changing their original order.
        chain = (
            f"[0:v]trim=start={left:.6f}:end={right:.6f},"
            f"setpts=PTS-STARTPTS,"
        )
        if style in ("플레이 중심", "예능형", "예능 중심", "복합"):
            strength = {"약": 0, "중": 1, "강": 2}.get(intensity, 1)
            zoom_table = {"플레이 중심": (1.04, 1.08, 1.12), "예능형": (1.06, 1.12, 1.18), "예능 중심": (1.06, 1.12, 1.18), "복합": (1.03, 1.06, 1.09)}
            zoom = zoom_table[style][strength]
            scaled_w = int(width * zoom)
            scaled_h = int(height * zoom)
            # H.264-friendly even dimensions; crop back to the source resolution.
            scaled_w += scaled_w % 2
            scaled_h += scaled_h % 2
            chain += (
                f"scale={scaled_w}:{scaled_h}:flags=lanczos,"
                f"crop={width}:{height}:(iw-ow)/2:(ih-oh)/2,"
            )
        else:
            chain += f"scale={width}:{height}:flags=lanczos,"
        chain += f"setsar=1,format=yuv420p[{label}]"
        filters.append(chain)
        labels.append(f"[{label}]")

    graph = ";".join(filters)
    graph += ";" + "".join(labels) + f"concat=n={len(labels)}:v=1:a=0[vout]"
    cmd = [
        "ffmpeg", "-y", "-i", source,
        "-filter_complex", graph,
        "-map", "[vout]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        destination,
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or exc.stdout or str(exc))[-5000:]
        raise RuntimeError(f"FFmpeg 렌더링 실패:\\n{details}") from exc

st.set_page_config(page_title='Game Video Auto Editor', layout='wide')
st.title('게임 영상 자동 편집기')
st.caption('컷편집 완료 영상 분석 → 구간별 편집 계획 → 1차 편집본 확인')
st.info('배경음악·자막을 추가하지 않습니다. 원본 오디오와 기존 컷 순서를 유지하는 것을 기본 원칙으로 합니다.')
uploaded=st.file_uploader('컷편집이 완료된 영상 업로드', type=['mp4','mov','mkv','m4v'])
if uploaded:
    upload_key = f"{uploaded.name}:{uploaded.size}"
    current_source = st.session_state.get('source')
    rendered_key = st.session_state.get('rendered_upload_key')
    if st.session_state.get('upload_key') != upload_key:
        remove_work_dir(st.session_state.get('work_dir'))
        for key in ('source', 'work_dir', 'frames', 'plan', 'rendered_upload_key'):
            st.session_state.pop(key, None)
        current_source = None
        rendered_key = None
        st.session_state['upload_key'] = upload_key
    if current_source and Path(current_source).exists():
        source = current_source
    elif rendered_key == upload_key:
        source = None
    else:
        suffix = Path(uploaded.name).suffix or '.mp4'
        work_dir = Path(tempfile.mkdtemp(prefix='upload_', dir=WORK_DIR))
        source_path = work_dir / f'input{suffix}'
        with source_path.open('wb') as dst:
            dst.write(uploaded.getbuffer())
        source = str(source_path)
        st.session_state['source'] = source
        st.session_state['work_dir'] = str(work_dir)
    if source is None:
        st.success('렌더링 작업용 임시 파일은 정리되었습니다. 결과물은 output 폴더에 보관되어 있습니다.')
        result_path = OUT_DIR / 'first_pass.mp4'
        if result_path.exists():
            st.video(str(result_path))
            st.download_button('1차 편집본 다운로드', result_path.read_bytes(), file_name='first_pass.mp4', mime='video/mp4')
    else:
      try:
        info=probe_video(source)
        st.write(f"길이: {info['duration']:.1f}초 · 해상도: {info['width']}×{info['height']} · FPS: {info['fps']}")
        api_key = st.text_input("OpenAI API 키", type="password", value=os.getenv("OPENAI_API_KEY", ""), help="API 키는 이 PC의 앱 실행 중에만 사용합니다. 코드나 GitHub에 저장하지 마세요.")
        if st.button('AI로 영상 전체 분석', type='primary', disabled=not bool(api_key.strip())):
            try:
                with st.spinner('영상 전체 프레임과 음성을 분석하고 있습니다. 영상 길이에 따라 시간이 걸릴 수 있습니다...'):
                    segments, summary, frames, transcript = analyze_video_with_api(source, api_key.strip(), st.session_state['work_dir'])
                st.session_state['frames'] = frames
                st.session_state['source'] = source
                st.session_state['info'] = info
                st.session_state['plan'] = segments
                st.session_state['analysis_summary'] = summary
                st.session_state['transcript'] = transcript
                st.success(f'전체 영상 분석 완료: {len(segments)}개 구간')
            except Exception as e:
                st.error(f'AI 분석 실패: {e}')
        if 'plan' in st.session_state and st.session_state.get('plan'):
            if st.session_state.get('analysis_summary'):
                st.info(st.session_state['analysis_summary'])
            st.subheader('전체 구간 분석 및 편집 판단')
            rows = []
            for i, seg in enumerate(st.session_state['plan']):
                rows.append({
                    "구간": i + 1,
                    "시작": format_time(seg["start"]),
                    "종료": format_time(seg["end"]),
                    "분류": seg["style"],
                    "판단 근거": seg.get("reason", ""),
                    "화면·음성 근거": seg.get("evidence", ""),
                    "편집 방향": seg.get("edit_direction", ""),
                    "강도": seg.get("intensity", "중"),
                    "신뢰도": f'{seg.get("confidence", 0.5):.0%}',
                })
            st.dataframe(rows, use_container_width=True, hide_index=True)
            st.subheader('구간별 세부 검토 및 수정')
            edited = []
            categories = ['플레이 중심', '예능 중심', '복합', '검토 필요']
            for i, seg in enumerate(st.session_state['plan']):
                title_text = f"구간 {i+1} · {format_time(seg['start'])}–{format_time(seg['end'])} · {seg['style']}"
                with st.expander(title_text, expanded=False):
                    a, b, d = st.columns(3)
                    start_sec = a.number_input('시작(초)', min_value=0.0, max_value=float(info['duration']), value=float(seg['start']), key=f'start_{i}')
                    end_sec = b.number_input('종료(초)', min_value=0.1, max_value=float(info['duration']), value=float(seg['end']), key=f'end_{i}')
                    category = d.selectbox('구간 분류', categories, index=categories.index(seg['style']), key=f'category_{i}')
                    reason = st.text_area('AI 판단 근거', value=seg.get('reason', ''), key=f'reason_{i}')
                    evidence = st.text_area('화면·음성 근거', value=seg.get('evidence', ''), key=f'evidence_{i}')
                    direction = st.text_area('제안 편집 방향', value=seg.get('edit_direction', ''), key=f'direction_{i}')
                    intensity = st.selectbox('편집 강도', ['약', '중', '강'], index=['약','중','강'].index(seg.get('intensity','중')) if seg.get('intensity','중') in ['약','중','강'] else 1, key=f'intensity_{i}')
                    edited.append({**seg, 'start': start_sec, 'end': end_sec, 'style': category, 'reason': reason, 'evidence': evidence, 'edit_direction': direction, 'intensity': intensity})
            st.session_state['plan'] = edited
            st.download_button('분석 및 편집 계획 JSON 다운로드', json.dumps(edited, ensure_ascii=False, indent=2), file_name='edit_plan.json', mime='application/json')
            if st.button('검토한 방향으로 1차 편집본 렌더링', type='primary'):
                target = str(OUT_DIR / 'first_pass.mp4')
                try:
                    with st.spinner('검토된 구간별 편집 방향으로 1차 편집본을 만들고 있습니다...'):
                        render_preview(st.session_state['source'], edited, target)
                    st.session_state['first_pass_ready'] = True
                    st.success('1차 편집본 생성 완료. 아래 영상과 구간별 판단을 검토해 주세요. 원본 임시 파일은 수정 렌더링을 위해 보관 중입니다.')
                    st.video(target)
                    st.download_button('1차 편집본 다운로드', Path(target).read_bytes(), file_name='first_pass.mp4', mime='video/mp4')
                except Exception as e:
                    Path(target).unlink(missing_ok=True)
                    st.error(f'렌더링 실패: {e}')
            if st.session_state.get('first_pass_ready'):
                st.warning('검토 후 수정이 필요하면 위 구간별 분류·시간·편집 방향을 변경하고 다시 렌더링하세요. 검토를 마치면 아래 버튼으로 원본 임시 파일을 정리할 수 있습니다.')
                if st.button('검토 완료 및 원본 임시 파일 정리'):
                    remove_work_dir(st.session_state.get('work_dir'))
                    st.session_state.pop('source', None)
                    st.session_state.pop('work_dir', None)
                    st.success('작업용 원본과 분석 임시 파일을 삭제했습니다. output의 결과물은 보존됩니다.')
      except Exception as e: st.error(str(e))
else:
    st.markdown('#### 작업 순서')
    st.markdown('1. 컷편집이 완료된 영상 업로드\n2. 전체 영상의 대표 프레임 확인\n3. 구간별 스타일 지정 및 검토\n4. 1차 편집본 렌더링\n5. 수정 요청 반영 후 최종본 확정')
    st.warning('AI는 전체 영상의 일정 간격 프레임과 원본 음성 전사를 함께 분석합니다. 샘플링 사이에만 나타난 짧은 장면은 놓칠 수 있으므로, 신뢰도가 낮거나 검토 필요로 표시된 구간은 원본을 직접 확인해 주세요.')