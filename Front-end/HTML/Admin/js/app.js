const paths={leaf:'M20 4c-9-3-16 3-14 10 2 6 12 6 14-10Z M4 21 15 10 M10 15l-1-5 M13 12l5 1',overview:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',chart:'M4 20V10 M10 20V4 M16 20v-7 M22 20H2',book:'M12 5v16 M12 5C8 2 4 3 2 4v15c4-1 7-1 10 2 3-3 6-3 10-2V4c-4-1-7-2-10 1Z',quiz:'M8 3h8v4H8z M7 5H4v16h16V5h-3 M8 12l2 2 5-5 M8 18h7',users:'M16 21v-2c0-4-12-4-12 0v2 M10 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8Z M17 4c4 0 4 6 0 6 M20 21v-3c0-2-1-3-3-3',message:'M21 4H3v13h4v4l5-4h9z M7 8h10 M7 12h6',cursor:'m4 3 6 18 3-7 7-3Z M14 15l5 6',settings:'M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8Z M9 3h6l1 3 3 1 2 5-2 5-3 1-1 3H9l-1-3-3-1-2-5 2-5 3-1Z',logout:'M10 4H4v16h6 M9 12h12 m-4-4 4 4-4 4',menu:'M3 5h18 M3 12h18 M3 19h18',search:'M10 3a7 7 0 1 0 0 14 7 7 0 0 0 0-14Z m5 12 6 6',arrow:'M4 12h16 m-5-5 5 5-5 5',up:'m5 14 6-6 5 4 4-7 M15 5h5v5',translate:'M3 5h12 M9 2v3 M5 8c1 5 5 8 9 9 M12 5c0 6-4 10-9 12 M14 21l4-11 4 11 M16 17h4',shield:'m12 2 9 4v6c0 5-9 10-9 10S3 17 3 12V6Z m-4 10 3 3 5-5',calendar:'M4 5h16v16H4z M8 2v6 M16 2v6 M4 10h16 M8 14h2 M14 14h2',clock:'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18Z M12 7v5l3 2',plus:'M12 4v16 M4 12h16',trash:'M3 6h18 M9 6V3h6v3 M6 6l1 15h10l1-15 M10 10v7 M14 10v7',close:'m5 5 14 14 M5 19 19 5',check:'m5 12 4 4L19 6',hand:'M7 13V6c0-3 3-3 3 0v5-8c0-3 3-3 3 0v8-7c0-3 3-3 3 0v8-5c0-3 3-3 3 0v8c0 9-11 10-13 5l-4-6c-2-3 1-5 3-3l2 2Z',spark:'m12 2 2 7 7 3-7 2-2 8-2-8-8-2 8-3Z',ripple:'M3 12c3-4 6 4 9 0s6 4 9 0 M3 6c3-4 6 4 9 0s6 4 9 0 M3 18c3-4 6 4 9 0s6 4 9 0',download:'M12 3v12 m-4-4 4 4 4-4 M4 17v4h16v-4'};
paths.edit='m16 3 5 5-12 12-6 1 1-6Z M14 5l5 5';
function icon(name){return '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+(paths[name]||paths.leaf)+'"/></svg>'}
function esc(x){return String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
const pages=[['overview','Overview','overview','A little clarity. A more connected world.'],['logs','AI Accuracy & Logs','chart','Every translation, a little more understanding.'],['materials','Sign Materials','book','A growing library of meaningful gestures.'],['quiz','Quiz Manager','quiz','Make learning a little more rewarding.'],['users','Users & Sessions','users','The people behind every connection.'],['feedback','Feedbacks','message','Listen, learn, and keep growing.'],['effects','Cursor Effects','cursor','Small details, a little forest magic.'],['profile','Profile Settings','settings','Your space in the Signrest community.']];
let state={page:document.body.dataset.page||'overview',filter:'all',query:'',modalType:'',profile:{name:'Administrator',email:''},logs:[]};
function initials(name){return name.split(' ').map(s=>s[0]).slice(0,2).join('')}
function person(name,sub=''){return '<div class="person"><span class="avatar">'+esc(initials(name))+'</span><div>'+esc(name)+(sub?'<small>'+esc(sub)+'</small>':'')+'</div></div>'}
function badge(text,type=''){return '<span class="badge '+type+'"><span class="dot"></span>'+text+'</span>'}
function table(headers,rows){return '<div class="table-wrap"><table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+(rows.length?rows.join(''):'<tr><td colspan="'+headers.length+'" class="empty">No matching records</td></tr>')+'</tbody></table></div>'}
function nav(){
 const destinations={overview:'/admin-dashboard/',logs:'/admin-dashboard/accuracy.html',materials:'/admin-dashboard/materials.html',users:'/admin-dashboard/user_management.html',profile:'/admin-dashboard/profile.html'};
 document.querySelectorAll('#admin-sidebar .nav-item[href]').forEach(link=>{
  const active=destinations[state.page]===new URL(link.href,location.origin).pathname;
  link.classList.toggle('active',active);
  if(active)link.setAttribute('aria-current','page');else link.removeAttribute('aria-current');
 });
}
const ready=['overview','logs','materials','users'];const files={'overview':'admin_dashboard','logs':'accuracy','materials':'materials','quiz':'quiz','users':'user_management','feedback':'feedback','effects':'effects','profile':'profile'};function navigate(page,filter){if(page!==state.page){if(!ready.includes(page)){toast('This page is coming soon.');return}saveState();location.href=files[page]+'.html'+(filter?'?filter='+filter:'');return}state.page=page;state.filter='all';state.query='';document.getElementById('search').value='';closeMobile();render();window.scrollTo(0,0)}
ready.push('profile');
function closeMobile(){document.getElementById('app').classList.remove('mobile-open')}
function collapseSidebar(){let app=document.getElementById('app');if(innerWidth<=800){app.classList.toggle('mobile-open');return}const collapsed=app.classList.toggle('collapsed');try{localStorage.setItem('signrest-admin-sidebar',collapsed?'collapsed':'expanded')}catch(e){}}
function searchView(q){state.query=q;logPage=1;if(state.page==='materials'){materialSearch();return}if(state.page==='logs'){clearTimeout(searchTimer);searchTimer=setTimeout(loadTranslations,300)}else renderContent()}
function setFilter(f){state.filter=f;logPage=1;if(state.page==='logs')loadTranslations();else renderContent()}
function pills(items){return '<div class="pills">'+items.map(([id,label])=>'<button class="pill '+(state.filter===id?'active':'')+'" onclick="setFilter(\''+id+'\')">'+label+'</button>').join('')+'</div>'}
function title(name,subtitle){return '<h1 class="view-title">'+name+'</h1><p class="view-sub">'+subtitle+'</p>'}
function footer(){if(state.page==='logs')return '';if(state.page==='materials')return '<footer class="foot"><span>'+icon('leaf')+'Signrest · Sign Materials</span></footer>';return '<footer class="foot"><span>'+icon('leaf')+'Signrest · Bringing understanding to every gesture.</span><span>Live data · Admin Portal</span></footer>'}
function updateProfile(){
 const name=state.profile.name;
 const nameElement=document.getElementById('admin-name');
 if(nameElement)nameElement.textContent=name;
 ['admin-initials','top-initials'].forEach(id=>{
  const element=document.getElementById(id);
  if(!element)return;
  element.replaceChildren();
  const photoUrl=state.profile.photo;
  if(photoUrl){
   try{
    const url=new URL(photoUrl,location.origin);
    if(url.protocol==='https:'||url.origin===location.origin){
     const image=document.createElement('img');
     image.src=url.href;
     image.alt='Administrator profile';
     image.style.cssText='width:100%;height:100%;object-fit:cover;border-radius:inherit';
     image.addEventListener('error',()=>{element.textContent=initials(name)},{once:true});
     element.append(image);
     return;
    }
   }catch(_){}
  }
  element.textContent=initials(name);
 });
}
async function loadSidebar(){
 const host=document.getElementById('adminSidebarHost');
 if(!host)return;
 // The server puts the sidebar in the page itself; only fetch when it is missing.
 if(!host.querySelector('#admin-sidebar')){
  const response=await fetch('/admin-dashboard/admin_sidebar.html',{credentials:'same-origin',cache:'no-store'});
  if(!response.ok)throw new Error('Unable to load the admin sidebar.');
  const template=document.createElement('template');
  template.innerHTML=(await response.text()).trim();
  host.replaceChildren(template.content);
 }
 nav();
 updateProfile();
}
async function loadAdminProfile(){try{const response=await fetch('/api/admin/profile',{credentials:'same-origin',headers:{Accept:'application/json'},cache:'no-store'});if(response.status===401||response.status===403){location.replace('/login');return}const result=await response.json();if(!response.ok||result.success===false)throw new Error(result.message||'Unable to load the administrator profile.');const profile=result.item;if(!profile||typeof profile.username!=='string'||!profile.username.trim())throw new Error('The server returned an invalid administrator profile.');state.profile={...state.profile,name:profile.username.trim(),email:typeof profile.email==='string'?profile.email:'',photo:typeof profile.profile_photo==='string'?profile.profile_photo:null};updateProfile()}catch(error){toast(error.message||'Unable to load the administrator profile.')}}
let toastTimer;function toast(message){let el=document.getElementById('toast');el.innerHTML=icon('check')+esc(message);el.classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>el.classList.remove('show'),3500)}
function renderContent(){document.getElementById('content').innerHTML='<div class="view">'+(state.page==='logs'?accuracyView():state.page==='materials'?materialsView():overviewView())+footer()+'</div>'}
function saveState(){if(['logs','materials','overview'].includes(state.page))return;try{let {page,filter,query,modalType,...rest}=state;localStorage.setItem('signrest-admin',JSON.stringify(rest))}catch(e){}}function loadState(){try{let saved=JSON.parse(localStorage.getItem('signrest-admin')||'null');if(saved&&!['logs','materials','overview'].includes(state.page))Object.assign(state,saved)}catch(e){}let f=new URLSearchParams(location.search).get('filter');if(f)state.filter=f}
function render(){saveState();let p=pages.find(p=>p[0]===state.page);document.title='Signrest — '+p[1];nav();renderContent()}
function logout(){if(['logs','materials'].includes(state.page)){toast('Use your application’s sign-out page to end your session.');return}document.getElementById('app').hidden=true;document.getElementById('app').style.display='none';let d=document.createElement('div');d.id='signed-out';d.className='card login-state';d.innerHTML=icon('leaf')+'<h1>See you soon.</h1><p>You’ve left the mock Admin Portal.<br>Your community will be here when you return.</p><button class="btn" onclick="returnToDemo()">Return to demo</button>';document.body.appendChild(d)}
function returnToDemo(){document.getElementById('signed-out')?.remove();document.getElementById('app').hidden=false;document.getElementById('app').style.display='';navigate('overview')}

let logPage=1, logModel='all', searchTimer;
const logPageSize=5;
let apiState={models:[],evaluations:[],total:0,evaluationStatus:'loading',logStatus:'loading',evaluationError:'',logError:''};
let logRequest, evaluationRequest, modelRequest;
function changeLogModel(value){logModel=value;logPage=1;loadTranslations()}
function moveLogPage(step){logPage=Math.max(1,Math.min(Math.max(1,Math.ceil(apiState.total/logPageSize)),logPage+step));loadTranslations()}
function resetLogFilters(){state.query='';state.filter='all';logModel='all';logPage=1;document.getElementById('search').value='';loadTranslations()}
function dateLabel(value){if(!value)return '—';const d=new Date(value);return Number.isNaN(d.getTime())?'—':d.toLocaleString()}
function confidenceLabel(value){return value===null?'Not available':value.toFixed(1)+'%'}
function accuracyLabel(value){return value===null?'—':value.toFixed(1)+'%'}
function statusBlock(status,error,empty,retry){
 if(status==='loading')return '<p class="empty" role="status">Loading records…</p>';
 if(status==='error')return '<div class="empty" role="alert">'+esc(error)+' <button class="text-button" onclick="'+retry+'()">Retry</button></div>';
 return '<p class="empty">'+empty+'</p>';
}
function updateConnection(){if(state.page==='overview'){const el=document.getElementById('connection-status');if(el){el.textContent=overviewState.status==='error'?'Connection unavailable':overviewState.status==='loading'?'Connecting…':'Connected';el.parentElement.dataset.state=overviewState.status}return}if(state.page==='materials'){const el=document.getElementById('connection-status');if(el)el.textContent=materialState.status==='error'?'Connection unavailable':materialState.status==='loading'?'Connecting…':'Connected';return}const el=document.getElementById('connection-status');if(el)el.textContent=apiState.logStatus==='error'||apiState.evaluationStatus==='error'?'Connection unavailable':apiState.logStatus==='loading'||apiState.evaluationStatus==='loading'?'Connecting…':'Connected'}
async function loadModels(){
 modelRequest?.abort();const controller=new AbortController();modelRequest=controller;
 try{const items=await window.SignrestAPI.models(controller.signal);if(controller.signal.aborted)return;apiState.models=items}
 catch(error){if(controller.signal.aborted)return;apiState.models=[];apiState.evaluationError=error.message||'Unable to load the model list.'}
 renderContent();
}
async function loadEvaluations(){
 evaluationRequest?.abort();const controller=new AbortController();evaluationRequest=controller;
 apiState.evaluationStatus='loading';apiState.evaluations=[];renderContent();updateConnection();
 try{const items=await window.SignrestAPI.evaluations(controller.signal);if(controller.signal.aborted)return;apiState.evaluations=items;apiState.evaluationStatus='ready'}
 catch(error){if(controller.signal.aborted)return;apiState.evaluationStatus='error';apiState.evaluationError=error.message||'Unable to reach FastAPI.'}
 renderContent();updateConnection();
}
async function loadTranslations(){
 logRequest?.abort();const controller=new AbortController();logRequest=controller;
 document.getElementById('modal').close();document.getElementById('modal-fields').innerHTML='';
 apiState.logStatus='loading';state.logs=[];apiState.total=0;renderContent();updateConnection();
 try{const result=await window.SignrestAPI.predictionLogs({page:logPage,page_size:logPageSize,q:state.query,model_key:logModel},controller.signal);if(controller.signal.aborted)return;state.logs=result.items;apiState.total=result.total;apiState.logStatus='ready'}
 catch(error){if(controller.signal.aborted)return;apiState.logStatus='error';apiState.logError=error.message||'Unable to reach FastAPI.'}
 renderContent();updateConnection();
}
function accuracyView(){
 const logs=state.logs,last=Math.max(1,Math.ceil(apiState.total/logPageSize)),start=(logPage-1)*logPageSize;
 const modeOptions='<option value="all" '+(logModel==='all'?'selected':'')+'>All modes</option>'+apiState.models.map(m=>'<option value="'+esc(m.key)+'" '+(m.key===logModel?'selected':'')+'>'+esc(m.name)+'</option>').join('');
 const cards=apiState.evaluations.map(e=>`
  <article class="card evaluation">
    <div class="kpi-top"><h3>${esc(e.name)}</h3><span class="icon-box">${icon('shield')}</span></div>
    <div class="kpi-value">${accuracyLabel(e.accuracy)}</div>
    <p>${esc(e.protocol||'Model evaluation')}</p>
    <div class="evaluation-meta">
      <span>${esc(e.correct??'—')} / ${esc(e.samples??'—')} correct</span>
      <span>${esc(dateLabel(e.evaluatedAt))}</span>
    </div>
  </article>`).join('');
 const rows=logs.map(l=>'<tr onclick="showLogDetails(\''+esc(l.id)+'\')"><td><strong>'+esc(l.id)+'</strong><small class="log-time">'+esc(dateLabel(l.createdAt))+'</small></td><td>'+person(l.user)+'</td><td>'+esc(l.mode)+'<small class="log-time">'+esc(l.source)+'</small></td><td>'+esc(l.output)+'</td><td><button class="icon-button" aria-label="View '+esc(l.id)+'" title="View prediction details" data-log-id="'+esc(l.id)+'" onclick="event.stopPropagation();showLogDetails(this.dataset.logId)">'+icon('arrow')+'</button></td></tr>');
 const ready=apiState.logStatus==='ready';
 return `
  <header class="accuracy-header">
    <div>
      <h1 class="view-title">AI Accuracy &amp; Logs</h1>
      <p>Review model accuracy and translation predictions.</p>
    </div>
    <button class="text-button" type="button" onclick="loadEvaluations();loadTranslations()">Refresh ${icon('arrow')}</button>
  </header>
  <div class="evaluation-heading"><h2 id="model-evaluations-title">Model evaluations</h2></div>
  ${apiState.evaluationStatus==='ready'&&cards
    ? `<section class="evaluation-grid" aria-labelledby="model-evaluations-title" tabindex="0">${cards}</section>`
    : statusBlock(apiState.evaluationStatus,apiState.evaluationError,'No model evaluations recorded.','loadEvaluations')}
  <section class="accuracy-logs" aria-labelledby="prediction-logs-title">
    <header class="logs-heading">
      <div><h2 id="prediction-logs-title">Translation prediction logs</h2>${ready?`<p>${apiState.total} records</p>`:''}</div>
      <div class="log-controls">
        <select class="period" aria-label="Translation mode" onchange="changeLogModel(this.value)">${modeOptions}</select>
        <button class="text-button" type="button" onclick="resetLogFilters()">Reset filters</button>
      </div>
    </header>
    ${ready?table(['Record / Time','User','Mode / Source','Prediction','Details'],rows):statusBlock(apiState.logStatus,apiState.logError,'','loadTranslations')}
    <div class="log-pagination">
      <span>${logs.length?start+1:0}–${Math.min(start+logs.length,apiState.total)} of ${apiState.total} predictions</span>
      <div>
        <button class="icon-button" type="button" aria-label="Previous page" onclick="moveLogPage(-1)" ${logPage===1||!ready?'disabled':''}>${icon('arrow').replace('<svg ','<svg class="previous-arrow" ')}</button>
        <span>Page ${logPage} of ${last}</span>
        <button class="icon-button" type="button" aria-label="Next page" onclick="moveLogPage(1)" ${logPage>=last||!ready?'disabled':''}>${icon('arrow')}</button>
      </div>
    </div>
  </section>`;
 const cards=apiState.evaluations.map((e,i)=>'<article class="card evaluation"><div class="kpi-top"><span>'+esc(e.name)+'</span><span class="icon-box '+(i%2?'tan':'')+'">'+icon('shield')+'</span></div><div class="kpi-value">'+accuracyLabel(e.accuracy)+'</div><p>'+esc(e.protocol||'Model evaluation')+'</p><div class="evaluation-meta"><span>'+(e.correct===null||e.correct===undefined?'—':esc(e.correct))+' / '+(e.samples===null||e.samples===undefined?'—':esc(e.samples))+' correct</span><span>'+esc(dateLabel(e.evaluatedAt))+'</span></div></article>').join('');
 const rows=logs.map(l=>'<tr style="cursor:pointer" onclick="showLogDetails(\''+esc(l.id)+'\')"><td><strong>'+esc(l.id)+'</strong><small class="log-time">'+esc(dateLabel(l.createdAt))+'</small></td><td>'+person(l.user)+'</td><td>'+esc(l.mode)+'<small class="log-time">'+esc(l.source)+'</small></td><td>'+esc(l.output)+'</td><td><button class="icon-button" aria-label="View '+esc(l.id)+'" title="View prediction details" data-log-id="'+esc(l.id)+'" onclick="event.stopPropagation();showLogDetails(this.dataset.logId)">'+icon('arrow')+'</button></td></tr>');
 return '<h1 class="view-title">AI Accuracy & Logs</h1>'+
 '<div class="evaluation-heading"><h2>Model evaluations</h2><button class="text-button" onclick="loadEvaluations();loadTranslations()">Refresh '+icon('arrow')+'</button></div>'+
 (apiState.evaluationStatus==='ready'&&apiState.evaluations.length?'<div class="evaluation-grid">'+cards+'</div>':statusBlock(apiState.evaluationStatus,apiState.evaluationError,'No model evaluations recorded.','loadEvaluations'))+
  '<div class="logs-heading"><div><h2>Translation prediction logs</h2><p>'+(apiState.logStatus==='ready'?apiState.total+' records · ':'')+'Read-only</p></div></div>'+
  '<div class="toolbar"><div class="log-controls"><select class="period" aria-label="Translation mode" onchange="changeLogModel(this.value)">'+modeOptions+'</select><button class="text-button" onclick="resetLogFilters()">Reset filters</button></div></div>'+
 (apiState.logStatus==='ready'?table(['Record / Time','User','Mode / Source','Prediction','Details'],rows):statusBlock(apiState.logStatus,apiState.logError,'','loadTranslations'))+
   '<div class="pg-pager"><button class="pg-btn" type="button" onclick="moveLogPage(-1)" '+(logPage===1||apiState.logStatus!=='ready'?'disabled':'')+'>Previous</button><span class="pg-label">Page '+logPage+' of '+last+'</span><button class="pg-btn" type="button" onclick="moveLogPage(1)" '+(logPage>=last||apiState.logStatus!=='ready'?'disabled':'')+'>Next</button></div>';
}
async function showLogDetails(id){
 const detailId=Number(id), fields=document.getElementById('modal-fields');
 document.getElementById('modal-title').textContent='Prediction '+id;
 fields.innerHTML='<p class="empty" role="status">Loading prediction…</p>';
 document.getElementById('modal').showModal();
 try{const item=await window.SignrestAPI.predictionLog(detailId);renderLogDetails(item)}
 catch(error){fields.innerHTML='<p class="empty" role="alert">'+esc(error.message||'Unable to load this prediction.')+'</p>'}
}
function renderLogDetails(item){
 const rows=[['User',item.user_name||'Unknown user'],['Date',dateLabel(item.created_at)],['Model',item.model],['Input type',item.model_input_type||'—'],['Input source',item.source||'—'],['Latency',item.latency_ms===null||item.latency_ms===undefined?'—':item.latency_ms+' ms']];
 const units=(item.prediction_items||[]).map(unit=>{
  const candidates=Array.isArray(unit.candidates)?unit.candidates:[];
  const possible=candidates.length?candidates.map(candidate=>{
   const label=candidate.candidate_label||candidate.label||'';
   return label?'<span class="prediction-candidate"><strong>'+esc(label)+'</strong><span>'+confidenceLabel(candidate.confidence_score===null||candidate.confidence_score===undefined?null:Number(candidate.confidence_score))+'</span></span>':'';
  }).join(''):'<span class="muted">No alternatives saved</span>';
  return '<tr><td><strong>'+esc(unit.predicted_label||'—')+'</strong></td><td>'+confidenceLabel(unit.confidence_score===null||unit.confidence_score===undefined?null:Number(unit.confidence_score))+'</td><td><div class="prediction-candidates">'+possible+'</div></td></tr>';
 }).join('');
 const predictionTable=units
  ?'<section class="detail-items"><h3>Individual predictions</h3><div class="table-wrap"><table class="prediction-item-table" aria-label="Individual signs and possible predictions"><thead><tr><th>Sign</th><th>Confidence</th><th>Possible signs</th></tr></thead><tbody>'+units+'</tbody></table></div></section>'
  :'<p class="log-time detail-items">No per-sign prediction details were saved for this record.</p>';
 document.getElementById('modal-fields').innerHTML=`<dl class="log-details">
  <div class="prediction-output"><dt>Predicted output</dt><dd>${esc(item.predicted_text||'—')}</dd></div>
  ${rows.map(([key,value])=>`<div><dt>${esc(key)}</dt><dd>${esc(value)}</dd></div>`).join('')}
 </dl>`+predictionTable;
}

document.getElementById('modal-close').innerHTML=icon('close');
(function(){var detailModal=document.getElementById('modal');if(detailModal)detailModal.addEventListener('mousedown',function(event){if(event.target===detailModal)detailModal.close()})})();document.addEventListener('keydown',e=>{if(e.key==='Escape')closeMobile()});loadState();if(['logs','materials','overview'].includes(state.page)){state.logs=[];state.materials=[];state.profile={name:'Administrator',email:''}}updateProfile();render();loadSidebar().catch(error=>toast(error.message||'Unable to load the admin sidebar.'));loadAdminProfile();
if (state.page === 'overview') {
  window.adminPageReady = loadOverview();
}
if (state.page === 'logs') {
  window.adminPageReady = Promise.allSettled([loadModels(), loadEvaluations(), loadTranslations()]);
}
if(state.page==='materials'){document.getElementById('search').setAttribute('aria-label','Search materials');document.getElementById('search').placeholder='Search materials…';loadMaterials()}
let savedTheme = 'light';
try { savedTheme = localStorage.getItem('signrest_theme') || 'light'; } catch (_) {}
document.documentElement.dataset.theme = savedTheme === 'dark' ? 'dark' : 'light';
