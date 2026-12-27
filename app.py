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
        if style not in ("플레이 중심", "예능형"):
            continue
        start = max(0.0, min(duration, float(seg["start"])))
        end = max(0.0, min(duration, float(seg["end"])))
        if end > start:
            selected.append((start, end, style))

    # Split at every edit boundary. For overlapping ranges, the stronger
    # entertainment treatment takes precedence over the gameplay treatment.
    boundaries = {0.0, duration}
    for start, end, _ in selected:
        boundaries.add(start)
        boundaries.add(end)
    points = sorted(boundaries)
    pieces = []
    for left, right in zip(points, points[1:]):
        if right - left < 0.01:
            continue
        mid = (left + right) / 2
        active = [style for start, end, style in selected if start <= mid < end]
        style = "예능형" if "예능형" in active else ("플레이 중심" if active else "기본 유지")
        pieces.append((left, right, style))

    if not pieces:
        raise RuntimeError("렌더링할 영상 구간을 만들지 못했습니다.")

    filters = []
    labels = []
    for i, (left, right, style) in enumerate(pieces):
        label = f"v{i}"
        # Each segment is independently trimmed, then timestamps are reset so
        # the concat filter can join them without changing their original order.
        chain = (
            f"[0:v]trim=start={left:.6f}:end={right:.6f},"
            f"setpts=PTS-STARTPTS,"
        )
        if style in ("플레이 중심", "예능형"):
            zoom = 1.10 if style == "플레이 중심" else 1.16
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
        if st.button('전체 영상 분석 시작', type='primary'):
            with st.spinner('대표 프레임을 추출하고 있습니다...'):
                frames=sample_frames(source,info['duration'])
            st.session_state['frames']=[(t, f) for t,f in frames]
            st.session_state['source']=source
            st.session_state['info']=info
            st.session_state['plan']=[{'start':round(t,2),'end':round(min(t+8,info['duration']),2),'style':'기본 유지','reason':'검토 후 편집 방향 지정'} for t,_ in frames]
        if 'frames' in st.session_state:
            st.subheader('영상 대표 장면')
            cols=st.columns(3)
            for i,(t,frame) in enumerate(st.session_state['frames']):
                with cols[i%3]:
                    st.image(frame,caption=f'{t:.1f}초',use_container_width=True)
            st.subheader('구간별 편집 방향 검토')
            edited=[]
            for i,seg in enumerate(st.session_state['plan']):
                with st.expander(f"구간 {i+1}: {seg['start']}s – {seg['end']}s",expanded=(i==0)):
                    a,b,c=st.columns(3)
                    start=a.number_input('시작(초)',min_value=0.0,max_value=float(info['duration']),value=float(seg['start']),key=f'a{i}')
                    end=b.number_input('종료(초)',min_value=0.1,max_value=float(info['duration']),value=float(seg['end']),key=f'b{i}')
                    style=c.selectbox('편집 방향',['기본 유지','플레이 중심','예능형'],index=['기본 유지','플레이 중심','예능형'].index(seg['style']),key=f'c{i}')
                    reason=st.text_input('판단 메모',value=seg['reason'],key=f'd{i}')
                    edited.append({'start':start,'end':end,'style':style,'reason':reason})
            st.session_state['plan']=edited
            st.download_button('편집 계획 JSON 다운로드',json.dumps(edited,ensure_ascii=False,indent=2),file_name='edit_plan.json',mime='application/json')
            if st.button('1차 편집본 렌더링'):
                target=str(OUT_DIR/'first_pass.mp4')
                work_dir = st.session_state.get('work_dir')
                try:
                    with st.spinner('1차 편집본을 렌더링하고 있습니다...'):
                        render_preview(st.session_state['source'],edited,target)
                    st.session_state['rendered_upload_key'] = upload_key
                    st.success('1차 편집본 생성 완료. 임시 원본과 작업 폴더를 정리했습니다.')
                    st.video(target)
                    st.download_button('1차 편집본 다운로드',Path(target).read_bytes(),file_name='first_pass.mp4',mime='video/mp4')
                except Exception as e:
                    Path(target).unlink(missing_ok=True)
                    st.error(f'렌더링 실패: {e}')
                finally:
                    remove_work_dir(work_dir)
                    st.session_state.pop('source', None)
                    st.session_state.pop('work_dir', None)
      except Exception as e: st.error(str(e))
else:
    st.markdown('#### 작업 순서')
    st.markdown('1. 컷편집이 완료된 영상 업로드\n2. 전체 영상의 대표 프레임 확인\n3. 구간별 스타일 지정 및 검토\n4. 1차 편집본 렌더링\n5. 수정 요청 반영 후 최종본 확정')
    st.warning('현재는 초기 MVP입니다. 장면의 의미를 자동으로 완벽히 이해하는 모델은 아직 연결되지 않았으며, 분석 후보와 편집 방향을 확인·조정하는 방식으로 시작합니다.')