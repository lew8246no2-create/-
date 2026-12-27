from __future__ import annotations
import json, shutil, subprocess, tempfile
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


def analyze_video_locally(source: str, work_dir: str):
    """Offline timeline segmentation using visual-change heuristics; no external AI/API."""
    info = probe_video(source)
    duration = float(info["duration"])
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError("영상을 열 수 없습니다.")

    # Inspect one frame per second at low resolution to identify likely scene changes.
    changes = []
    previous = None
    second = 0
    while second < duration:
        cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        ok, frame = cap.read()
        if ok:
            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                diff = cv2.absdiff(previous, gray)
                score = float(diff.mean())
                if score >= 24:
                    changes.append((float(second), score))
            previous = gray
        second += 1
    cap.release()

    # Avoid over-segmentation: accept scene-change candidates at least 5s apart,
    # then add a maximum-duration boundary so the whole video remains reviewable.
    boundaries = [0.0]
    for ts, score in changes:
        if ts - boundaries[-1] >= 5.0 and duration - ts >= 2.0:
            boundaries.append(ts)
    max_span = 30.0
    expanded = [0.0]
    for boundary in boundaries[1:]:
        while boundary - expanded[-1] > max_span:
            expanded.append(expanded[-1] + max_span)
        expanded.append(boundary)
    while duration - expanded[-1] > max_span:
        expanded.append(expanded[-1] + max_span)
    expanded.append(duration)
    expanded = sorted(set(round(x, 2) for x in expanded if 0 <= x <= duration))

    segments = []
    preview_frames = []
    cap = cv2.VideoCapture(source)
    for left, right in zip(expanded, expanded[1:]):
        if right - left < 0.5:
            continue
        midpoint = (left + right) / 2
        cap.set(cv2.CAP_PROP_POS_MSEC, midpoint * 1000)
        ok, frame = cap.read()
        if ok:
            preview_frames.append((midpoint, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        segments.append({
            "start": round(left, 2),
            "end": round(right, 2),
            "style": "검토 필요",
            "reason": "외부 AI를 사용하지 않는 로컬 분석입니다. 이 구간의 장면 의미는 자동 판정하지 않았습니다.",
            "evidence": "초당 프레임의 화면 변화량으로 구간 경계를 추정했습니다. 플레이/예능 여부를 의미적으로 판별한 결과는 아닙니다.",
            "edit_direction": "대표 프레임과 원본 영상을 확인한 뒤 플레이 중심 또는 예능 중심으로 직접 분류하세요.",
            "intensity": "약",
            "confidence": 0.0,
        })
    cap.release()
    if not segments:
        raise RuntimeError("분석 가능한 영상 구간을 만들지 못했습니다.")
    return segments, "로컬 화면 변화 분석 완료. 외부 API 전송이나 유료 AI 호출은 없습니다.", preview_frames, ""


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
        st.caption("오프라인 분석 모드: 외부 AI API·API 키·유료 호출 없이 이 PC에서 화면 변화 기반으로 구간을 나눕니다.")
        if st.button('로컬에서 영상 구간 분석', type='primary'):
            try:
                with st.spinner('PC에서 영상 전체의 화면 변화를 분석하고 있습니다...'):
                    segments, summary, frames, transcript = analyze_video_locally(source, st.session_state['work_dir'])
                st.session_state['frames'] = frames
                st.session_state['source'] = source
                st.session_state['info'] = info
                st.session_state['plan'] = segments
                st.session_state['analysis_summary'] = summary
                st.session_state['transcript'] = transcript
                st.success(f'로컬 분석 완료: {len(segments)}개 구간')
            except Exception as e:
                st.error(f'로컬 분석 실패: {e}')
        if 'plan' in st.session_state and st.session_state.get('plan'):
            if st.session_state.get('analysis_summary'):
                st.info(st.session_state['analysis_summary'])
            st.subheader('전체 구간 분할 및 편집 방향 검토')
            if st.session_state.get('frames'):
                st.caption('각 구간의 대표 프레임을 확인하고 직접 분류해 주세요. 이 모드는 화면 변화만 감지하며 장면 의미를 AI처럼 추측하지 않습니다.')
                frame_cols = st.columns(3)
                for frame_index, (frame_time, frame_image) in enumerate(st.session_state['frames']):
                    with frame_cols[frame_index % 3]:
                        st.image(frame_image, caption=f'대표 프레임 {format_time(frame_time)}', use_container_width=True)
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
            st.subheader('구간별 분류 및 편집 방향 지정')
            edited = []
            categories = ['플레이 중심', '예능 중심', '복합', '검토 필요']
            for i, seg in enumerate(st.session_state['plan']):
                title_text = f"구간 {i+1} · {format_time(seg['start'])}–{format_time(seg['end'])} · {seg['style']}"
                with st.expander(title_text, expanded=False):
                    a, b, d = st.columns(3)
                    start_sec = a.number_input('시작(초)', min_value=0.0, max_value=float(info['duration']), value=float(seg['start']), key=f'start_{i}')
                    end_sec = b.number_input('종료(초)', min_value=0.1, max_value=float(info['duration']), value=float(seg['end']), key=f'end_{i}')
                    category = d.selectbox('구간 분류', categories, index=categories.index(seg['style']), key=f'category_{i}')
                    reason = st.text_area('판단 근거 / 검토 메모', value=seg.get('reason', ''), key=f'reason_{i}')
                    evidence = st.text_area('화면 변화 분석 근거', value=seg.get('evidence', ''), key=f'evidence_{i}')
                    direction = st.text_area('직접 지정할 편집 방향', value=seg.get('edit_direction', ''), key=f'direction_{i}')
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
    st.warning('이 버전은 외부 API를 사용하지 않습니다. 화면 변화 기반 구간 분할만 자동화하며, 플레이/예능 의미 분류와 편집 판단은 사용자가 직접 검토해야 합니다.')