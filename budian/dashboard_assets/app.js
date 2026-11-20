'use strict';
const zh=navigator.language.toLowerCase().startsWith('zh');
const t=zh?{subtitle:'推理服务 · 实时监控',activitytitle:'请求活动',activitylegend:'绿色：活动序列 · 红色：排队请求',memorytitle:'显存使用',utiltitle:'GPU 利用率',powertitle:'GPU 功耗',foot:'只读监控 · 资源为整机采样；累计 token 仅统计成功请求的 usage，引擎峰值为采样窗口计数（含缓存），TTFT 仅统计流式响应',sampling:'每 2 秒采样 · 最近 120 点',active:'活动序列',activeRequests:'正在处理的请求',latency:'单请求低延迟',throughputObjective:'多请求吞吐',idle:'空闲',queue:'排队请求',limit:'当前 / 最大并发',kv:'KV 池使用率',memory:'主机可用内存',reason:'调度状态',requests:'收到的推理请求',available:'服务就绪',unavailable:'服务未就绪',network:'监控连接中断',nodata:'暂无采样数据',updated:'更新于',power:'功耗',load:'利用率',meanpower:'平均功耗',meanmemory:'平均显存',cpumean:'平均 CPU 利用率',hostmean:'平均主机内存使用',interrupted:'上次服务中断',exitcode:'退出码',throughput:'平均输出吞吐（自启动）',totalrate:'平均总吞吐（自启动）',nativepeak:'引擎计数峰值（含缓存）',window:'窗口',mtp:'MTP 草稿接受率',mtpnote:'仅诊断，不代表加速',input:'累计输入 tokens',output:'累计输出 tokens',ttftp50:'TTFT P50（最近样本）',ttftmean:'TTFT 平均值',ttftbest:'最快 TTFT',speed:'P50 请求输出速度（含等待）'}:{subtitle:'Inference service · Live monitoring',activitytitle:'Request activity',activitylegend:'Green: active sequences · Red: queued requests',memorytitle:'GPU memory',utiltitle:'GPU utilization',powertitle:'GPU power',foot:'Read-only · Host/device-wide resources; token totals use successful request usage; engine peak uses sampled counter windows including cache; TTFT uses streaming responses',sampling:'2s sampling · Last 120 points',active:'Active sequences',activeRequests:'Requests in progress',latency:'Single-request latency',throughputObjective:'Multi-request throughput',idle:'Idle',queue:'Queued requests',limit:'Current / max concurrency',kv:'KV pool usage',memory:'Host memory available',reason:'Scheduling state',requests:'Inference requests received',available:'Service ready',unavailable:'Service not ready',network:'Monitor disconnected',nodata:'No samples yet',updated:'Updated',power:'Power',load:'Utilization',meanpower:'Mean power',meanmemory:'Mean memory',cpumean:'Mean CPU utilization',hostmean:'Mean host memory used',interrupted:'Last service interruption',exitcode:'Exit code',throughput:'Average output throughput (session)',totalrate:'Average total throughput (session)',nativepeak:'Peak engine token rate (includes cache)',window:'Window',mtp:'MTP draft acceptance',mtpnote:'Diagnostic only; not speedup',input:'Input tokens accounted',output:'Output tokens accounted',ttftp50:'TTFT P50 (recent samples)',ttftmean:'Mean TTFT',ttftbest:'Fastest TTFT',speed:'P50 request output rate (including wait)'};
document.documentElement.lang=zh?'zh-CN':'en';for(const id of ['subtitle','activitytitle','activitylegend','memorytitle','utiltitle','powertitle','foot','sampling'])document.getElementById(id).textContent=t[id];
const traces={activity:[],memory:[],util:[],power:[]};let busy=false;
const fmt=(v,d=0)=>typeof v==='number'&&Number.isFinite(v)?v.toLocaleString(undefined,{maximumFractionDigits:d}):'—';
const sum=(rows,key)=>rows.length&&rows.every(r=>Number.isFinite(r[key]))?rows.reduce((n,r)=>n+r[key],0):null;
const card=(label,value,detail='')=>{const el=document.createElement('article');el.className='card';for(const [cls,text]of [['label',label],['value',value],['detail',detail]]){const p=document.createElement('div');p.className=cls;p.textContent=text;el.append(p);}return el;};
function draw(id){const canvas=document.getElementById(id),ratio=devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;canvas.width=w*ratio;canvas.height=h*ratio;const ctx=canvas.getContext('2d');ctx.scale(ratio,ratio);const style=getComputedStyle(document.documentElement),rows=traces[id],valid=rows.flat().filter(Number.isFinite);document.getElementById(id+'empty').textContent=valid.length?'':t.nodata;ctx.strokeStyle=style.getPropertyValue('--line');ctx.lineWidth=1;for(let i=0;i<4;i++){ctx.beginPath();ctx.moveTo(0,8+i*(h-22)/3);ctx.lineTo(w,8+i*(h-22)/3);ctx.stroke();}if(!valid.length)return;const max=id==='util'?100:Math.max(1,...valid)*1.1;const series=id==='activity'?2:1;for(let s=0;s<series;s++){ctx.strokeStyle=style.getPropertyValue(s?'--red':'--green');ctx.lineWidth=2;ctx.lineJoin='round';ctx.beginPath();let connected=false;rows.forEach((row,i)=>{const v=row[s];if(!Number.isFinite(v)){connected=false;return;}const x=4+i/Math.max(1,rows.length-1)*(w-8),y=h-14-v/max*(h-24);if(!connected){ctx.moveTo(x,y);connected=true;}else ctx.lineTo(x,y);});ctx.stroke();}}
function schedulingReason(reason) {
  const labels = {
    static_until_telemetry: zh ? '等待后端指标，使用配置限额' : 'Waiting for metrics; using configured limits',
    telemetry_current_hold: zh ? '指标正常，保持当前限额' : 'Metrics current; holding limits',
    telemetry_stale_hold: zh ? '指标过期，保持保守限额' : 'Metrics stale; holding reduced limits',
    resource_pressure: zh ? '资源压力，减少接纳' : 'Resource pressure; reducing admission',
    sustained_headroom: zh ? '持续有余量，逐步恢复并发' : 'Sustained headroom; restoring concurrency',
    observed_ttft_pressure: zh ? '首 token 等待增加，减少接纳' : 'First-token latency increased; reducing admission',
    static_legacy: zh ? '使用固定准入上限' : 'Using fixed admission limits'
  };
  return labels[reason] || (reason || '').replaceAll('_', ' ');
}

const phaseNames = zh ? {
  starting: '正在启动', loading: '正在加载模型', binding: '正在启动 API',
  ready: '服务就绪', recovering: '正在恢复', stopping: '正在停止', stopped: '已停止',
  exited: '监督进程已退出', failed: '启动失败', backend_failed: '推理后端失败',
  gateway_failed: 'API 服务失败', load_timeout: '加载超时',
  context_limit_failed: '上下文确认失败', applying_context_ceiling: '正在应用上下文上限'
} : {
  starting: 'Starting', loading: 'Loading model', binding: 'Starting API',
  ready: 'Ready', recovering: 'Recovering', stopping: 'Stopping', stopped: 'Stopped',
  exited: 'Supervisor exited', failed: 'Startup failed', backend_failed: 'Backend failed',
  gateway_failed: 'API failed', load_timeout: 'Load timed out',
  context_limit_failed: 'Context verification failed', applying_context_ceiling: 'Applying context ceiling'
};

const deploymentNames = zh ? {
  initialized: '发布管理已初始化', staged: '候选已登记', checking_current: '检查当前版本',
  stopping_current: '进入维护窗口', starting_candidate: '加载并验证候选', committed: '版本已确认',
  rolling_back: '正在恢复原版本', rolled_back: '已恢复原版本', rollback_failed: '恢复失败，需处理',
  interrupted: '升级中断，保留已确认版本', failed: '发布操作失败'
} : {
  initialized: 'Release management initialized', staged: 'Candidate staged', checking_current: 'Checking current release',
  stopping_current: 'Entering maintenance window', starting_candidate: 'Loading and checking candidate', committed: 'Release confirmed',
  rolling_back: 'Restoring previous release', rolled_back: 'Previous release restored', rollback_failed: 'Recovery needs intervention',
  interrupted: 'Upgrade interrupted; confirmed release retained', failed: 'Release operation failed'
};

function renderService(data) {
  const a = data.admission || {};
  const supervisor = data.supervisor || {};
  const profile = a.service_configuration || {};
  const current = a.context_hard_limit ?? supervisor.context?.effective_tokens;
  const target = supervisor.context?.target_tokens;
  const sampling = profile.sampling || {};
  const retry = supervisor.restart_attempt;
  const cause = supervisor.context?.reason || supervisor.reason;
  const reasons = {
    backend_exited: zh ? '推理进程意外退出' : 'Backend exited unexpectedly',
    backend_unhealthy: zh ? '后端连续健康检查失败' : 'Consecutive backend health checks failed',
    gateway_exited: zh ? 'API 意外退出' : 'API exited unexpectedly',
    engine_model_or_kv_capacity: zh ? '按模型及 KV 容量调整' : 'Fitted to model and KV capacity',
    engine_context_unavailable: zh ? '后端未报告上下文容量' : 'Backend context unavailable',
    engine_context_ceiling_mismatch: zh ? '后端上下文与配置不匹配' : 'Backend context mismatch',
    verified_context_mismatch: zh ? '实际容量与验收配置不同' : 'Context differs from verified configuration'
  };
  const phase = phaseNames[supervisor.phase] || (zh ? '状态未知' : 'Unknown state');
  let detail = reasons[cause] || supervisor.error_type || '';
  if (retry != null) {
    detail += ` ${zh ? '恢复尝试' : 'Recovery attempt'} ${retry}/${supervisor.restart_limit ?? '—'}`;
  }
  document.getElementById('service-info').replaceChildren(
    card(zh ? '服务阶段' : 'Service phase', phase, detail.trim()),
    card(zh ? '生效上下文 / 目标' : 'Effective / target context',
      `${fmt(current)} / ${fmt(target)}`, 'tokens'),
    card(zh ? '推理配置' : 'Inference configuration',
      profile.backend || '—', [profile.model_type, profile.quantization, profile.kv_dtype].filter(Boolean).join(' · ')),
    card(zh ? '模板与身份注入' : 'Template and identity injection', profile.template_source || '—',
      profile.system_prompt_enabled == null ? '' :
        (profile.system_prompt_enabled ? (zh ? '服务端宪法已开启' : 'Server constitution enabled') :
          (zh ? '使用客户端系统提示' : 'Client system prompt'))),
    card(zh ? '默认采样' : 'Default sampling',
      `T ${fmt(sampling.temperature, 2)} · P ${fmt(sampling.top_p, 2)}`,
      `${zh ? '默认输出预算' : 'Default output budget'} ${fmt(sampling.default_output_tokens)} tokens`),
    card(zh ? '最近就绪' : 'Last ready', supervisor.last_ready_time_unix == null ? '—' :
      new Date(supervisor.last_ready_time_unix * 1000).toLocaleString()),
    card(zh ? '发布与恢复' : 'Release and recovery', deploymentNames[data.deployment?.phase] || '—',
      data.deployment?.time_unix == null ? '' : new Date(data.deployment.time_unix * 1000).toLocaleString())
  );
  if (data.service !== 'available' && supervisor.phase && supervisor.phase !== 'unknown') {
    document.getElementById('status').textContent = phase;
  }
}

function append(id,row){traces[id].push(row);if(traces[id].length>120)traces[id].shift();draw(id);}
function render(data){const a=data.admission||{},p=a.performance||{},r=data.resources||{},host=r.host||{},gpus=r.gpus||[],resourceMetrics=data.resource_summary?.metrics||{};const status=document.getElementById('status');status.textContent=t[data.service]||t.unavailable;status.classList.toggle('online',data.service==='available');document.getElementById('updated').textContent=`${t.updated} ${new Date(data.sampled_at_unix*1000).toLocaleTimeString()}`;document.getElementById('summary').replaceChildren(card(t.activeRequests,fmt(a.active_requests),`${fmt(a.active_sequences)} ${t.active}`),card(t.queue,fmt(a.waiting_requests)),card(t.limit,`${fmt(a.concurrency_limit)} / ${fmt(a.hard_concurrency_limit)}`),card(t.kv,a.kv_usage==null?'—':`${fmt(a.kv_usage*100,1)}%`));document.getElementById('details').replaceChildren(card(t.memory,host.memory_available_bytes==null?'—':`${fmt(host.memory_available_bytes/2**30,1)} GiB`),card(t.requests,fmt(p.counts?.received_requests)),card(t.interrupted,data.last_interruption?new Date(data.last_interruption.time_unix*1000).toLocaleString():'—',data.last_interruption?(data.last_interruption.kind==='gateway_exited'?(zh?'API 服务':'API server'):data.last_interruption.kind==='backend_unhealthy'?(zh?'后端健康检查失败':'Backend health check failed'):`${t.exitcode}: ${fmt(data.last_interruption.exit_code)}`):''),card(t.cpumean,resourceMetrics.host_cpu_utilization_percent?.mean==null?'—':`${fmt(resourceMetrics.host_cpu_utilization_percent.mean,1)}%`),card(t.hostmean,resourceMetrics.host_memory_used_bytes?.mean==null?'—':`${fmt(resourceMetrics.host_memory_used_bytes.mean/2**30,1)} GiB`),card(t.reason,a.workload_objective?`${a.resource_policy?.mode==='ultra'?'Ultra':'Standard'} · ${t[a.workload_objective==='throughput'?'throughputObjective':a.workload_objective]||a.workload_objective}`:'—',schedulingReason(a.reason)));document.getElementById('performance').replaceChildren(card(t.throughput,p.output_tokens_per_second==null?'—':`${fmt(p.output_tokens_per_second,2)} tok/s`),card(t.totalrate,p.total_tokens_per_second==null?'—':`${fmt(p.total_tokens_per_second,2)} tok/s`),card(t.nativepeak,p.native_engine_throughput?.peak?.total_tokens_per_second==null?'—':`${fmt(p.native_engine_throughput.peak.total_tokens_per_second,2)} tok/s`,p.native_engine_throughput?.peak?`${t.window}: ${fmt(p.native_engine_throughput.peak.window_seconds,1)} s`:''),card(t.mtp,a.mtp?.acceptance_ratio==null?'—':`${fmt(a.mtp.acceptance_ratio*100,1)}%`,t.mtpnote),card(t.input,fmt(p.input_tokens)),card(t.output,fmt(p.output_tokens)),card(t.ttftp50,p.ttft_p50_seconds==null?'—':`${fmt(p.ttft_p50_seconds*1000,1)} ms`),card(t.ttftmean,p.ttft_mean_seconds==null?'—':`${fmt(p.ttft_mean_seconds*1000,1)} ms`),card(t.ttftbest,p.fastest_ttft_seconds==null?'—':`${fmt(p.fastest_ttft_seconds*1000,1)} ms`),card(t.speed,p.request_output_tokens_per_second_p50==null?'—':`${fmt(p.request_output_tokens_per_second_p50,2)} tok/s`));const gpuList=document.getElementById('gpus'),metrics=data.resource_summary?.metrics||{};gpuList.replaceChildren();for(const g of gpus){const avgPower=metrics[`gpu_${g.index}_power_watts`]?.mean,avgMemory=metrics[`gpu_${g.index}_memory_used_mib`]?.mean;gpuList.append(card(g.name,`${fmt(g.memory_used_mib==null?null:g.memory_used_mib/1024,1)} / ${fmt(g.memory_total_mib==null?null:g.memory_total_mib/1024,1)} GiB`,`${t.power}: ${fmt(g.power_watts,1)} W · ${t.load}: ${fmt(g.utilization_percent)}% · ${t.meanpower}: ${fmt(avgPower,1)} W · ${t.meanmemory}: ${fmt(avgMemory==null?null:avgMemory/1024,1)} GiB`));}append('activity',[a.active_sequences??null,a.waiting_requests??null]);const mem=sum(gpus,'memory_used_mib');append('memory',[mem==null?null:mem/1024]);append('power',[sum(gpus,'power_watts')]);append('util',[gpus.length&&gpus.every(g=>Number.isFinite(g.utilization_percent))?Math.max(...gpus.map(g=>g.utilization_percent)):null]);}
async function poll(){if(busy)return;busy=true;const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),9000);try{const response=await fetch('/api/status',{signal:controller.signal,cache:'no-store'});if(!response.ok)throw Error('status');const data = await response.json();render(data);renderService(data);}catch{document.getElementById('status').textContent=t.network;document.getElementById('status').classList.remove('online');}finally{clearTimeout(timeout);busy=false;}}
function redraw(){for(const id of Object.keys(traces))draw(id);}addEventListener('resize',redraw);matchMedia('(prefers-color-scheme: dark)').addEventListener('change',redraw);redraw();poll();setInterval(poll,2000);
