"""Edge AI benchmark | evidence-first, presentation-ready dashboard."""
import json
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
HAILO = 'Pi 5 + Hailo-8'
JETSON = 'Jetson Orin Nano'
COLORS = {HAILO: '#13a58e', JETSON: '#5678d9'}
ORDER = ['Idle', 'Batch 1', 'Batch 8']

st.set_page_config(page_title='Edge AI | 결과 분석 리포트', page_icon='⚡', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"], [data-testid="stApp"]{font-family:'Noto Sans KR',sans-serif}
.block-container{max-width:100% !important;width:100% !important;padding:1.5rem clamp(1.25rem,3vw,4rem) 3rem !important;}
[data-testid="stMainBlockContainer"]{max-width:100% !important;}
[data-testid="stMain"]{min-width:0;}
[data-testid="stHorizontalBlock"]{gap:1.2rem;}
[data-testid="column"]{min-width:0;}
[data-testid="stPlotlyChart"]{width:100%;min-width:0;}
@media(max-width:900px){.block-container{padding:1rem 1rem 2rem !important;}.hero{padding:20px 22px !important;}.hero h2{font-size:21px !important;}}
[data-testid="stSidebar"]{background:#f4f7fb}
h1{font-size:2.05rem!important;letter-spacing:-.045em}h2{font-size:1.5rem!important}h3{font-size:1.13rem!important}
.hero{background:linear-gradient(115deg,#142842,#233d60);color:#fff;border-radius:19px;padding:28px 32px;margin:8px 0 22px}
.hero .eyebrow{font-size:12px;letter-spacing:.13em;color:#a7e8e0;font-weight:800}
.hero h2{font-size:26px!important;line-height:1.48;color:white;margin:10px 0 8px}
.hero p{font-size:14px;color:#dbe8f5;line-height:1.8;margin:0}
.insight{border-left:5px solid #12a38c;background:#edf9f6;padding:15px 19px;border-radius:0 12px 12px 0;margin:14px 0 22px;line-height:1.8;color:#173c38}
.caution{border-left:4px solid #dfaa41;background:#fff8e9;padding:13px 18px;border-radius:0 10px 10px 0;margin:14px 0 20px;color:#665020;line-height:1.75}
.sectionhint{color:#667589;font-size:14px;margin-top:-8px;margin-bottom:14px}
[data-testid="stMetric"]{background:#f3f7fc;border:1px solid #e4ebf5;border-radius:13px;padding:16px 18px}
[data-testid="stMetricLabel"]{font-size:13px!important;color:#4f6177}
[data-testid="stMetricValue"]{font-size:28px!important;color:#152a45}
[data-testid="stPlotlyChart"]{border:1px solid #e9eef5;border-radius:14px;padding:8px 10px;background:white}
hr{margin:24px 0!important}

/* FINAL readability overrides: metric cards and labels */
[data-testid="stMetric"], div[data-testid="stMetric"] {
 background:#f0f5fb !important; background-color:#f0f5fb !important;
 border:1px solid #cbd8e8 !important; border-radius:16px !important;
 padding:20px 22px !important; box-shadow:0 2px 7px rgba(21,42,69,.04) !important;
}
[data-testid="stMetric"] *, [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
 color:#334155 !important; opacity:1 !important;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] *,
[data-testid="stMetric"] [data-testid="stMetricValue"] {
 color:#102a43 !important; opacity:1 !important; font-size:2rem !important;
 font-weight:800 !important; line-height:1.25 !important;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
 font-size:1rem !important; font-weight:700 !important;
}
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {opacity:1 !important;}
[data-testid="stSidebar"] {background:#f5f8fc !important;}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p {font-size:.95rem !important;}
[data-testid="stMarkdownContainer"] p {line-height:1.7;}
[data-testid="stDataFrame"] {font-size:14px;}
</style>''', unsafe_allow_html=True)

@st.cache_data
def load_data():
    h = json.loads((DATA/'hailo_details.json').read_text(encoding='utf-8-sig'))
    hr = pd.DataFrame(h['runs']).rename(columns={'mean_power_W':'power_w','e2e_fps':'fps','fps_per_W':'fps_w','eval_duration_s':'duration_s'})
    hr['device'] = HAILO
    jr = pd.read_csv(DATA/'jetson'/'jetson_power_delta_per_run.csv', encoding='utf-8-sig').rename(columns={'mean_module_power_w':'power_w','e2e_fps':'fps','fps_per_module_w':'fps_w'})
    jr['device'] = JETSON
    jr['condition'] = jr['batch'].map({1:'Batch 1',8:'Batch 8'})
    idle_json = json.loads((DATA/'jetson'/'idle_summary.json').read_text(encoding='utf-8-sig'))
    idle = pd.DataFrame([{'device':JETSON,'condition':'Idle','run':int(x['run'].split('run')[-1]),'power_w':x['mean_power_w'],'fps':None,'fps_w':None,'duration_s':None} for x in idle_json['runs']])
    all_runs = pd.concat([hr,jr,idle],ignore_index=True,sort=False)
    for c in ['power_w','fps','fps_w','duration_s','run']:
        all_runs[c] = pd.to_numeric(all_runs[c], errors='coerce')
    all_runs['condition'] = all_runs['condition'].astype(str)
    review = pd.read_csv(DATA/'detection'/'jetson_visual_review.csv',encoding='utf-8-sig')
    return hr,jr,all_runs,review

hr,jr,runs,review = load_data()
summary = runs.groupby(['device','condition'],as_index=False).agg(power=('power_w','mean'),power_sd=('power_w','std'),fps=('fps','mean'),fps_sd=('fps','std'),n=('power_w','count'))

def val(device,condition,column):
    r=summary[(summary.device==device)&(summary.condition==condition)]
    return float(r.iloc[0][column]) if len(r) and pd.notna(r.iloc[0][column]) else float('nan')

def chart_style(fig,height=360):
    fig.update_layout(height=height,margin=dict(l=15,r=35,t=18,b=15),font=dict(family='Noto Sans KR, Arial',size=13,color='#293a50'),paper_bgcolor='white',plot_bgcolor='white',legend_title_text='',legend=dict(orientation='h',y=1.13,x=0),hovermode='closest')
    fig.update_xaxes(showgrid=False,zeroline=False)
    fig.update_yaxes(gridcolor='#edf1f7',zeroline=False)
    return fig

def bars(frame,metric,label,category='condition',height=360):
    fig=px.bar(frame,x=category,y=metric,color='device',barmode='group',color_discrete_map=COLORS,text_auto='.2f',category_orders={'condition':ORDER},labels={metric:label,category:'실험 조건','device':'플랫폼'})
    fig.update_traces(textposition='outside',cliponaxis=False)
    fig.update_yaxes(rangemode='tozero')
    return chart_style(fig,height)

def insight(head,body):
    st.markdown(f'<div class="insight"><b>{head}</b><br>{body}</div>',unsafe_allow_html=True)

def hero(kicker,title,desc):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h2>{title}</h2><p>{desc}</p></div>',unsafe_allow_html=True)

def section(title,description=None):
    st.subheader(title)
    if description: st.markdown(f'<div class="sectionhint">{description}</div>',unsafe_allow_html=True)

pages=['01 · 핵심 결론','02 · 처리 성능','03 · 소비전력','04 · 에너지 효율','05 · 객체 탐지 검증','06 · 시스템 자원','07 · 반복 측정 신뢰성','08 · 실험 방법·검증 과제']
with st.sidebar:
    st.markdown('### ⚡ EDGE AI LAB')
    st.caption('RESULTS REPORT · 2026.11')
    st.divider()
    page=st.radio('분석 페이지',pages,label_visibility='collapsed')
    st.divider()
    st.markdown('**비교 대상**')
    st.markdown('🟢 Pi 5 + Hailo-8  \n🔵 Jetson Orin Nano')
    st.caption('YOLOv8n · INT8 · COCO 1,000장')
    st.caption('전력 동시 측정: 조건별 3회')
    st.divider()

st.title('Edge AI 하드웨어 비교 분석 · FINAL')
st.caption('Batch 1 · Batch 8  |  COCO 1,000장  |  조건별 3회 측정')

if page==pages[0]:
    hero('EXECUTIVE SUMMARY','속도는 Jetson이 소폭 앞서고, 측정 전력은 Hailo 시스템이 낮았습니다.','단, 전력 계측 경계가 다르므로 이를 곧바로 동일 기준의 에너지 효율 우위로 해석할 수 없습니다.')
    a,b,c,d=st.columns(4)
    a.metric('Jetson · Batch 8 속도',f'{val(JETSON,"Batch 8","fps"):.2f} FPS')
    b.metric('Hailo · Batch 8 속도',f'{val(HAILO,"Batch 8","fps"):.2f} FPS')
    c.metric('Jetson · Batch 8 전력',f'{val(JETSON,"Batch 8","power"):.2f} W')
    d.metric('Hailo · Batch 8 전력',f'{val(HAILO,"Batch 8","power"):.2f} W')
    section('① 실제로 얼마나 차이가 날까?','Batch 8 · 전력 동시 측정 3회 평균')
    left,right=st.columns(2)
    with left:
        st.markdown('**처리량 (FPS)**')
        st.plotly_chart(bars(summary[summary.condition=='Batch 8'],'fps','FPS',height=300),use_container_width=True)
    with right:
        st.markdown('**측정 입력 전력 (W)**')
        st.plotly_chart(bars(summary[summary.condition=='Batch 8'],'power','W',height=300),use_container_width=True)
    fps_diff=(val(JETSON,'Batch 8','fps')/val(HAILO,'Batch 8','fps')-1)*100
    insight('핵심 해석',f'Batch 8에서 Jetson의 FPS는 Hailo 시스템보다 약 <b>{fps_diff:.1f}%</b> 높습니다. Hailo의 측정 입력 전력은 더 낮지만, 측정 지점이 달라 같은 기준의 절대 효율 비교는 불가능합니다.')
    section('② 주요 분석 결과')
    st.markdown('**성능:** 두 플랫폼 모두 Batch 8에서 Batch 1보다 높은 처리량을 기록했습니다.  \n**신뢰성:** 3회 반복 평균과 표준편차로 변동성을 확인할 수 있으나, 장기간 재현성 검증은 별도입니다.  \n**정확도:** Jetson 첫 20장의 검출 수는 Batch 1·8 모두 106개지만, 이미지별 검출 구성은 달랐습니다.')

elif page==pages[1]:
    hero('PERFORMANCE','Batch 8은 두 플랫폼 모두 처리량을 높였습니다.','이 그래프는 Clean Benchmark가 아닌 전력 동시 측정 3회의 E2E FPS입니다.')
    perf=summary[summary.condition!='Idle']
    section('Batch별 E2E FPS','막대 위 숫자는 3회 평균입니다.')
    st.plotly_chart(bars(perf,'fps','FPS'),use_container_width=True)
    b1j,b8j=val(JETSON,'Batch 1','fps'),val(JETSON,'Batch 8','fps')
    b1h,b8h=val(HAILO,'Batch 1','fps'),val(HAILO,'Batch 8','fps')
    insight('관측 결과',f'Batch 1 → 8에서 Jetson은 <b>{(b8j/b1j-1)*100:+.1f}%</b>, Hailo 시스템은 <b>{(b8h/b1h-1)*100:+.1f}%</b>의 FPS 변화를 보였습니다. 배치 처리에 따른 실행 오버헤드 분산이 가능한 설명이지만, 원인 확정에는 단계별 계측이 필요합니다.')
    section('Jetson 실행 단계별 지연','Jetson 제공 로그의 단계별 평균. End-to-end는 전체 지연이므로 다른 단계와 합산하지 않습니다.')
    rows=[]
    labels={'preprocess':'전처리','inference_call_including_h2d_d2h_sync':'추론 호출(전송·동기화 포함)','postprocess':'후처리','end_to_end':'E2E 전체'}
    for batch in [1,8]:
        for run in [1,2,3]:
            p=DATA/'jetson'/f'batch{batch}_run{run:02d}'/'summary.json'
            if p.exists():
                data=json.loads(p.read_text(encoding='utf-8-sig'))
                for key,display in labels.items():
                    item=data.get('latency_ms',{}).get(key)
                    if isinstance(item,dict) and isinstance(item.get('mean'),(float,int)):
                        rows.append({'condition':f'Batch {batch}','stage':display,'latency':item['mean']})
    if rows:
        lat=pd.DataFrame(rows).groupby(['condition','stage'],as_index=False).latency.mean()
        fig=px.bar(lat,x='condition',y='latency',color='stage',barmode='group',text_auto='.1f',labels={'condition':'배치','latency':'평균 지연 (ms)','stage':'구간'})
        st.plotly_chart(chart_style(fig,400),use_container_width=True)

elif page==pages[2]:
    hero('POWER','두 장치 모두 Batch 처리 시 Idle보다 입력 전력이 증가했습니다.','전력 측정 위치가 다르므로 장치 간 W 수치는 측정 범위를 명시한 상태로 비교해야 합니다.')
    section('작업별 평균 입력 전력','오차막대는 실행 3회 평균값의 표본표준편차(SD)입니다.')
    p=summary.copy()
    fig=px.bar(p,x='condition',y='power',color='device',barmode='group',error_y='power_sd',text_auto='.2f',category_orders={'condition':ORDER},color_discrete_map=COLORS,labels={'power':'평균 입력 전력 (W)','condition':'조건','device':'플랫폼'})
    fig.update_traces(textposition='outside',cliponaxis=False)
    st.plotly_chart(chart_style(fig,390),use_container_width=True)
    section('Idle 대비 추가 소비전력','동일 장치 내 Idle 평균을 차감한 값입니다.')
    active=p[p.condition!='Idle'].copy()
    active['delta_w']=active.apply(lambda r:r['power']-val(r['device'],'Idle','power'),axis=1)
    st.plotly_chart(bars(active,'delta_w','추가 전력 (W)',height=330),use_container_width=True)
    insight('이 값의 의미','Idle 대비 추가 전력은 <b>작업 실행으로 증가한 해당 측정 지점의 입력 전력</b>입니다. Jetson GPU 또는 Hailo NPU의 단독 전력으로 해석하면 안 됩니다.')
    with st.expander('실제 전력 로그 펼쳐 보기',expanded=False):
        device=st.selectbox('장치',[HAILO,JETSON])
        condition=st.selectbox('조건',ORDER)
        run=st.selectbox('회차',[1,2,3])
        if device==HAILO:
            item=hr[(hr.condition==condition)&(pd.to_numeric(hr.run)==run)]
            if len(item):
                r=item.iloc[0];f=DATA/'hailo_raw'/str(r.original_csv)
                if f.exists():
                    raw=pd.read_csv(f,encoding='utf-8-sig')
                    fig=px.line(raw,x='Time(s)',y='PBUS(W)',labels={'Time(s)':'측정 경과 시간 (s)','PBUS(W)':'입력 전력 (W)'})
                    if condition!='Idle':fig.add_vrect(x0=float(r.record_start_s),x1=float(r.record_end_s),opacity=.12,fillcolor='#13a58e',line_width=0)
                    st.plotly_chart(chart_style(fig),use_container_width=True)
        else:
            path=DATA/'jetson'/ (f'idle_run{run:02d}.log' if condition=='Idle' else f'batch{1 if condition=="Batch 1" else 8}_run{run:02d}/telemetry.log')
            if path.exists():
                watts=[int(m.group(1))/1000 for line in path.read_text(encoding='utf-8',errors='replace').splitlines() if (m:=re.search(r'VDD_IN\s+(\d+)mW/',line))]
                if watts:st.plotly_chart(chart_style(px.line(pd.DataFrame({'sample':range(len(watts)),'watts':watts}),x='sample',y='watts',labels={'sample':'샘플 순서','watts':'VDD_IN (W)'})),use_container_width=True)
                st.caption('X축은 시간(초)이 아니라 샘플 순서입니다.')

elif page==pages[3]:
    hero('ENERGY EFFICIENCY','같은 장치 안에서 Batch 변화에 따른 효율을 먼저 해석합니다.','FPS/W 및 에너지 추정치는 측정 전력 경계가 서로 달라 절대 우열 판정에 사용하지 않습니다.')
    work=runs[runs.condition!='Idle'].copy()
    work['fps_w_calc']=work['fps']/work['power_w']
    agg=work.groupby(['device','condition'],as_index=False).agg(fps_w=('fps_w_calc','mean'))
    section('실행별 FPS/W를 평균한 결과','각 Run의 E2E FPS ÷ 해당 Run 평균 입력 전력 → 3회 평균')
    st.plotly_chart(bars(agg,'fps_w','FPS/W'),use_container_width=True)
    work['mwh_1000']=work['power_w']*work['duration_s']/3.6
    energy=work.groupby(['device','condition'],as_index=False).agg(mwh_1000=('mwh_1000','mean'))
    section('1,000장 처리 에너지 추정치','평균 전력 × 실행 시간으로 추정. 전력 파형 적분값이 아닙니다.')
    st.plotly_chart(bars(energy,'mwh_1000','mWh / 1,000장'),use_container_width=True)
    insight('해석 기준','동일 장치에서 Batch 1과 8을 비교하는 데 초점을 맞추세요. 장치 간 차이는 <b>Raspberry Pi 전체 시스템 입력</b>과 <b>Jetson 모듈 VDD_IN</b>이라는 서로 다른 측정 경계를 함께 표시해야 합니다.')

elif page==pages[4]:
    hero('DETECTION VALIDATION','총 검출 수는 같지만, 어떤 객체를 검출했는지는 달랐습니다.','Jetson COCO 첫 20장에 대한 시각적 검토입니다. 정량 mAP 평가를 대체하지 않습니다.')
    a,b,c,d=st.columns(4)
    a.metric('검토 이미지','20장')
    b.metric('Batch 1 검출','106개')
    c.metric('Batch 8 검출','106개')
    d.metric('검출 수 변화 이미지','13 / 20')
    section('검출 수가 달라진 이미지 분포','개수의 변화 방향만 나타냅니다. 정확도 개선·저하를 의미하지 않습니다.')
    counts=pd.DataFrame([{'변화':'B8 증가','이미지 수':6},{'변화':'동일','이미지 수':7},{'변화':'B8 감소','이미지 수':7}])
    fig=px.bar(counts,x='변화',y='이미지 수',text='이미지 수',color='변화',color_discrete_map={'B8 증가':'#13a58e','동일':'#9aa9bc','B8 감소':'#e6a45d'})
    fig.update_traces(textposition='outside')
    st.plotly_chart(chart_style(fig,280),use_container_width=True)
    section('실제 이미지 나란히 비교','선택한 이미지의 Bounding Box와 Confidence Score를 직접 확인할 수 있습니다.')
    notes={'1268':'Batch 8에서 실제 새(bird 0.37)가 추가 검출되었습니다.','1425':'동일 음식 영역에서 donut → cake 클래스 차이가 나타납니다.','1503':'Batch 1의 mouse 0.21 검출이 Batch 8에서는 사라졌습니다.','1584':'버스 창문 부근 사람 검출이 Batch 8에서 추가되었습니다.','785':'스키 영역의 겹친 박스가 Batch 8에서 하나로 줄었습니다.','632':'책장 안 책 관련 박스가 증가했습니다. 중복 여부는 미확정입니다.','1675':'고양이 영역 중첩 검출이 감소했습니다. NMS 오류 여부는 미확정입니다.'}
    ids=review.image_id.astype(int).astype(str).tolist()
    focus=st.selectbox('이미지 ID',ids,index=ids.index('1268'))
    row=review[review.image_id.astype(str)==focus].iloc[0]
    st.markdown(f'**이미지 {focus}** · Batch 1: **{int(row.batch1_count)}개** → Batch 8: **{int(row.batch8_count)}개**')
    l,r=st.columns(2)
    for col,batch in [(l,1),(r,8)]:
        with col:
            st.markdown(f'**Batch {batch}**')
            path=DATA/'detection'/f'batch{batch}'/f'{int(focus):012d}.jpg'
            if path.exists():st.image(str(path),use_container_width=True)
            else:st.warning('이미지 누락')
    insight('이 이미지에서 확인할 점',notes.get(focus,str(row.review)))
    st.caption('검출 수·시각적 관찰은 정성적 근거입니다. GT annotation과 매칭한 Precision, Recall, mAP 또는 NMS 좌표 IoU 검증은 포함하지 않습니다.')
    with st.expander('20장 전체 검토표 및 CSV'):
        st.dataframe(review,use_container_width=True,hide_index=True)
        st.download_button('검토표 CSV 다운로드',review.to_csv(index=False).encode('utf-8-sig'),file_name='jetson_detection_review.csv',mime='text/csv')

elif page==pages[5]:
    hero('SYSTEM RESOURCES','CPU·RAM·온도는 측정 범위를 통일해야 해석할 수 있습니다.','아래 값은 11월 3일 활동 보고서의 별도 과거 실험입니다. 최신 전력 3회 실험과 결합하지 않습니다.')
    resource=pd.DataFrame([{'플랫폼':JETSON,'RAM (MB)':1062.0,'CPU 사용률 (%)':15.57,'CPU 온도 (°C)':49.30},{'플랫폼':HAILO,'RAM (MB)':472.40,'CPU 사용률 (%)':22.25,'CPU 온도 (°C)':49.46}])
    section('과거 Batch 1 자원 사용량','2026-11-03 WE-Meet 보고서 기반 · 별도 실험')
    st.dataframe(resource,hide_index=True,use_container_width=True)
    insight('자원 지표 해석','CPU 사용률은 <b>코어별 평균인지, 시스템 전체 평균인지</b> 정의가 필요합니다. RAM 사용량도 시스템 전체/프로세스 기준을 맞추기 전에는 우열로 해석하지 않습니다.')
    st.markdown('**다음 실험에서 수집할 항목:** CPU 사용률 산식, 코어 수, RAM 기준, CPU/GPU/NPU 사용률, 온도, 클록, 측정 간격, Run별 시계열.')

elif page==pages[6]:
    hero('REPEATABILITY','평균만 보여주지 않고, 반복 측정의 흔들림도 함께 보여줍니다.','각 조건 3회 실행 평균의 표본 SD 및 변동계수(CV)를 계산했습니다.')
    stats=summary.copy()
    stats['power_cv']=stats.power_sd/stats.power*100
    stats['fps_cv']=stats.fps_sd/stats.fps*100
    section('전력 측정 변동계수 (CV)','CV = 표본표준편차 ÷ 평균 × 100. 낮을수록 이번 3회 측정 간 변동이 작습니다.')
    st.plotly_chart(bars(stats,'power_cv','전력 CV (%)',height=330),use_container_width=True)
    section('FPS 변동계수 (CV)','Idle은 FPS 측정이 없으므로 제외합니다.')
    st.plotly_chart(bars(stats[stats.condition!='Idle'],'fps_cv','FPS CV (%)',height=330),use_container_width=True)
    insight('신뢰성 해석','표준편차가 작으면 <b>해당 3회 측정의 반복성</b>을 뒷받침합니다. 하지만 다른 날짜·소프트웨어·환경에서도 재현된다는 증거는 아닙니다.')
    with st.expander('회차별 원본 수치와 통계표'):
        st.dataframe(runs[['device','condition','run','power_w','fps','fps_w']].sort_values(['device','condition','run']),hide_index=True,use_container_width=True)
        st.dataframe(stats[['device','condition','n','power','power_sd','power_cv','fps','fps_sd','fps_cv']].round(4),hide_index=True,use_container_width=True)
        st.download_button('회차별 측정 CSV',runs.to_csv(index=False).encode('utf-8-sig'),file_name='edge_ai_run_metrics.csv',mime='text/csv')

else:
    hero('METHODOLOGY & DEFENSE','어떤 값을, 어디서, 어떻게 측정했는지 설명할 수 있어야 합니다.','교수님 질문에 대비해 계산식·측정 경계·미검증 사항을 한곳에 모았습니다.')
    section('핵심 계산식')
    st.markdown('''**E2E FPS** = 처리 이미지 수 ÷ E2E 실행 시간(s)  
**FPS/W** = 같은 Run의 E2E FPS ÷ 해당 Run 평균 입력 전력(W)  
**1,000장 에너지 추정(mWh)** = 평균 입력 전력(W) × 실행 시간(s) ÷ 3.6  
**Idle 대비 증가 전력(W)** = Batch 평균 입력 전력 − 같은 장치 Idle 평균 입력 전력  
**CV(%)** = 표본 SD ÷ 평균 × 100''')
    section('실험 범위와 측정 경계')
    st.markdown('''| 항목 | Hailo 시스템 | Jetson |
|---|---|---|
| 장치 | Raspberry Pi 5 + Hailo-8 | Jetson Orin Nano |
| 전력 지점 | USB-C DC 입력 | 모듈 VDD_IN |
| 실험 | Idle / Batch 1 / Batch 8 | Idle / Batch 1 / Batch 8 |
| 반복 | 각 3회 | 각 3회 |
| 평가 | COCO 1,000장, INT8 | COCO 1,000장, INT8 |
| 대기·워밍업 | 평가 구간에서 제외 설명 | 모델 로딩·워밍업 제외 설명 |
| 전력 시간 정렬 | 제공 파일 ESTIMATED, 동기화 확인 필요 | 로그 기반, 구간 정렬 확인 필요 |''')
    section('추가 분석 항목')
    checks=[('반복성','3회 평균·SD·CV 구현','Clean 10회 결과 및 재실험'),('E2E 범위','FPS 계산식 및 Jetson 단계별 지연 표시','두 팀 H2D/D2H·후처리 범위 합의'),('탐지 검증','Jetson 20쌍 이미지 비교','COCO GT 매칭·Hailo 동일 검토'),('Confidence 0.2 / IoU 0.7','시각적 사례 및 한계 설명','임계값 민감도 실험·참고문헌'),('Detection head 3 vs 6','검증 질문 기록','Netron 출력 텐서별 분류·회귀 구조 확인'),('CPU·RAM','과거 보고서 수치 별도 표기','사용률 정의·새 Run별 로그'),('환경 및 SW','일부 장치·런타임 정보 확보','OS·라이브러리·클록·전력 모드 버전표')]
    st.dataframe(pd.DataFrame(checks,columns=['항목','현재 확보','추가 검증']),hide_index=True,use_container_width=True)
    st.markdown('**근거 자료:** Hailo 3회 측정 데이터·README, Jetson 전력 로그/실행별 summary, Jetson 첫 20장 Batch 1·8 검출 이미지, 2026-11-03 WE-Meet 활동 보고서. 모델·환경 상세 버전과 Clean 10회 원본은 추후 보완 대상입니다.')
