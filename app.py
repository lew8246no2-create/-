from __future__ import annotations
import json, shutil, subprocess, tempfile
from pathlib import Path
import cv2
import streamlit as st

APP_DIR = Path(__file__).parent
OUT_DIR = APP_DIR / 'output'
OUT_DIR.mkdir(exist_ok=True)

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
    # Initial safe renderer: preserve original audio and cuts; apply only approved scale/punch-in segments.
    duration = probe_video(source)['duration']
    filters=[]
    for seg in plan:
        if seg.get('style') not in ('플레이 중심','예능형'): continue
        start=max(0,float(seg['start'])); end=min(duration,float(seg['end']))
        if end<=start: continue
        strength=1.10 if seg['style']=='플레이 중심' else 1.16
        filters.append(f"between(t\\,{start:.3f}\\,{end:.3f})")
    if not filters:
        cmd=['ffmpeg','-y','-i',source,'-c:v','libx264','-preset','veryfast','-crf','20','-c:a','copy',destination]
    else:
        expr='+'.join(filters)
        vf=f"scale=iw*1.16:ih*1.16,crop=iw/1.16:ih/1.16:iw/2:ih/2,scale=trunc(iw/({expr}*0.16+1)):trunc(ih/({expr}*0.16+1)),setsar=1"
        # Render conservatively: no BGM, subtitles, or audio replacement.
        cmd=['ffmpeg','-y','-i',source,'-vf',vf,'-c:v','libx264','-preset','veryfast','-crf','20','-c:a','copy',destination]
    subprocess.run(cmd,check=True)

st.set_page_config(page_title='Game Video Auto Editor', layout='wide')
st.title('게임 영상 자동 편집기')
st.caption('컷편집 완료 영상 분석 → 구간별 편집 계획 → 1차 편집본 확인')
st.info('배경음악·자막을 추가하지 않습니다. 원본 오디오와 기존 컷 순서를 유지하는 것을 기본 원칙으로 합니다.')
uploaded=st.file_uploader('컷편집이 완료된 영상 업로드', type=['mp4','mov','mkv','m4v'])
if uploaded:
    suffix=Path(uploaded.name).suffix or '.mp4'
    with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer()); source=tmp.name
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
                try:
                    with st.spinner('1차 편집본을 렌더링하고 있습니다...'): render_preview(st.session_state['source'],edited,target)
                    st.success('1차 편집본 생성 완료. 확인 후 수정할 구간을 알려주세요.')
                    st.video(target)
                    st.download_button('1차 편집본 다운로드',Path(target).read_bytes(),file_name='first_pass.mp4',mime='video/mp4')
                except Exception as e: st.error(f'렌더링 실패: {e}')
    except Exception as e: st.error(str(e))
else:
    st.markdown('#### 작업 순서')
    st.markdown('1. 컷편집이 완료된 영상 업로드\n2. 전체 영상의 대표 프레임 확인\n3. 구간별 스타일 지정 및 검토\n4. 1차 편집본 렌더링\n5. 수정 요청 반영 후 최종본 확정')
    st.warning('현재는 초기 MVP입니다. 장면의 의미를 자동으로 완벽히 이해하는 모델은 아직 연결되지 않았으며, 분석 후보와 편집 방향을 확인·조정하는 방식으로 시작합니다.')