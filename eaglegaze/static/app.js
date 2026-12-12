// EAGLE browser UI
const $ = id => document.getElementById(id);
let config, folder = '', parent = '', deviceChanged = false;
const groups = {
  'Video sampling': ['person_target_fps','object_target_fps','face_target_fps','gaze_target_fps','head_pose_target_fps'],
  'Person': ['person_detection_backend','person_det_thresh','person_smoothing_window','person_max_switch_gap','person_track_postprocess','person_duplicate_iou','person_stitch_max_gap_sec','person_min_duration_ratio','person_part_distance_scale','person_part_min_conf','reuse_cached_persons'],
  'Object': ['object_detection_backend','object_det_thresh','object_smoothing_window','selected_object_classes','reuse_cached_objects'],
  'Face': ['face_detection_backend','face_det_thresh','face_smoothing_window','face_fallback_min_size_scale','reuse_cached_faces'],
  'Gaze': ['gaze_detection_backend','head_pose_detection_backend','gaze_det_thresh','gaze_point_smoothing_sec','gaze_target_radius','reuse_cached_gaze'],
  'Visualization': ['visualization_mode','render_video','render_estimated_frames_only','heatmap_alpha'],
  'Tracking': Object.keys({track_high_thresh:0,track_low_thresh:0,new_track_thresh:0,track_buffer:0,match_thresh:0,with_reid:0,proximity_thresh:0,appearance_thresh:0})
};
const trackerNames = new Set(groups.Tracking);
function label(name) {return fieldLabel(name);}
function helpButton(topic) {const button=document.createElement('button');button.type='button';button.className='help';button.textContent='?';button.dataset.help=topic;button.onclick=()=>showHelp(topic);return button;}
function showHelp(topic) {
  $('helpTitle').textContent = topic === 'overview' ? tr('overview') : groups[topic] ? groupLabel(topic) : fieldLabel(topic);
  const body = $('helpBody');
  body.replaceChildren();
  if (groups[topic]) {
    const list = document.createElement('dl');
    for (const name of groups[topic]) {
      const term = document.createElement('dt');
      term.textContent = fieldLabel(name);
      const description = document.createElement('dd');
      description.textContent = name === 'selected_object_classes' ? tr('classesHelp') : explainField(name, language);
      list.append(term, description);
    }
    body.append(list);
  } else {
    body.textContent = topic === 'overview' ? tr('overviewBody') : explainField(topic, language);
  }
  $('helpDialog').dataset.topic = topic;
  if (!$('helpDialog').open) $('helpDialog').showModal();
}
function updateClassCount(){const checks=[...document.querySelectorAll('#classList input')];const counter=$('classCount');if(counter)counter.textContent=`${checks.filter(c=>c.checked).length} / ${checks.length} ${tr('selected')}`;}
function makeClasses() {const box=document.createElement('div');box.className='class-picker';const bar=document.createElement('div');bar.className='class-toolbar';const search=document.createElement('input');search.id='classSearch';search.type='search';search.placeholder=tr('search');search.oninput=()=>{const query=search.value.trim().toLowerCase();box.querySelectorAll('.class-option').forEach(el=>el.hidden=!el.dataset.name.includes(query));};bar.append(search);const controls=document.createElement('div');controls.className='class-controls';for(const [key,condition] of [['all',()=>true],['none',()=>false],['person',name=>name==='person']]){const button=document.createElement('button');button.type='button';button.dataset.i18n=key;button.textContent=tr(key);button.onclick=()=>{box.querySelectorAll('#classList input').forEach(input=>input.checked=condition(input.value));updateClassCount();};controls.append(button);}const count=document.createElement('span');count.id='classCount';controls.append(count);const list=document.createElement('div');list.id='classList';list.className='class-list';for(const item of config.classes){const option=document.createElement('label');option.className='class-option';option.dataset.name=item.toLowerCase();const input=document.createElement('input');input.type='checkbox';input.value=item;input.checked=true;input.onchange=updateClassCount;option.append(input,document.createTextNode(item));list.append(option);}box.append(bar,controls,list);updateClassCount();return box;}
function makeField(name, value) {
  const choices=config.choices[name];const wrap=document.createElement('div');wrap.className=name==='selected_object_classes'?'field class-field':typeof value==='boolean'?'check':'field';
  const heading=document.createElement('div');heading.className='label-row';const title=document.createElement('label');title.dataset.field=name;title.textContent=fieldLabel(name);title.htmlFor=name;heading.append(title);
  if(name==='selected_object_classes'){wrap.append(heading,makeClasses());return wrap;}
  let input;if(choices){input=document.createElement('select');for(const item of choices)input.add(new Option(item,item));input.value=value;}else{input=document.createElement('input');if(typeof value==='boolean'){input.type='checkbox';input.checked=value;}else{input.type='number';input.step=Number.isInteger(value)?'1':'any';input.min='0';input.value=value;}}input.id=name;
  if(input.type==='checkbox')wrap.append(input,heading);else wrap.append(heading,input);return wrap;
}
async function request(url, options) {
  const response = await fetch(url,options), data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}
async function init() {
  config = await request('/api/config');
  for (const device of config.devices) $('device').add(new Option(device,device));
  $('device').addEventListener('change',()=>{deviceChanged=true;});
  $('warnings').textContent=config.warnings.join(' ');
  if (!config.devices_ready) refreshDevices();
  const settings=$('settings');
  for (const [group,names] of Object.entries(groups)) {
    const section=document.createElement('section'); section.className='group';
    const heading=document.createElement('div');heading.className='group-heading';const headingText=document.createElement('h3');headingText.dataset.group=group;headingText.textContent=groupLabel(group);heading.append(headingText,helpButton(group));
    const grid=document.createElement('div'); grid.className='grid';
    for (const name of names) grid.append(makeField(name,trackerNames.has(name)?config.tracker[name]:config.defaults[name]));
    section.append(heading,grid); settings.append(section);
  }
  $('language').value=language;$('language').onchange=()=>{language=$('language').value;localStorage.setItem('eaglegaze-language',language);localize();if($('helpDialog').open)showHelp($('helpDialog').dataset.topic);};document.querySelectorAll('.help[data-help]').forEach(button=>button.onclick=()=>showHelp(button.dataset.help));$('closeHelp').onclick=()=>$('helpDialog').close();localize();
  $('exit').onclick=async()=>{if(!window.confirm(tr('exitConfirm')))return;try{await request('/api/exit',{method:'POST'});$('message').textContent=tr('exited');$('run').disabled=true;}catch(error){$('message').textContent=error.message;}};
  $('browse').onclick=()=>openFolder(folder || undefined);
  $('closePicker').onclick=()=>$('picker').close();
  $('parent').onclick=()=>openFolder(parent);
  $('go').onclick=()=>openFolder($('folder').value);
  $('run').onclick=start;
  $('input_path').addEventListener('change',()=>{
    const path=$('input_path').value.trim();
    if (path && !$('output_dir').value.trim()) $('output_dir').value=path.replace(/\.[^/.]+$/,'');
    showPreview(path);
  });
}
async function refreshDevices() {
  try {
    const next=await request('/api/config');
    const current=$('device').value;
    $('device').replaceChildren();
    for (const device of next.devices) $('device').add(new Option(device,device));
    if (deviceChanged && next.devices.includes(current)) $('device').value=current;
    $('warnings').textContent=next.warnings.join(' ');
    if (!next.devices_ready) setTimeout(refreshDevices,3000);
  } catch(error) {setTimeout(refreshDevices,5000);}
}
async function openFolder(path) {
  try {
    const data=await request('/api/files'+(path?'?path='+encodeURIComponent(path):''));
    folder=data.path; parent=data.parent; $('folder').value=folder;
    const list=$('files'); list.replaceChildren();
    for (const item of data.items) {
      const button=document.createElement('button'); button.textContent=(item.directory?'📁 ':'🎞 ') + item.name;
      button.onclick=()=>item.directory?openFolder(item.path):selectFile(item.path);
      list.append(button);
    }
    $('picker').showModal();
  } catch (error) {$('message').textContent=error.message;}
}
function selectFile(path) {
  $('input_path').value=path; $('output_dir').value=path.replace(/\.[^/.]+$/,''); $('picker').close();showPreview(path);
}
function collect() {
  const data={input_path:$('input_path').value.trim(),output_dir:$('output_dir').value.trim(),device:$('device').value,updates:{}};
  for (const names of Object.values(groups)) for (const name of names) {
    const input=$(name);
    let value;
    if (name==='selected_object_classes') value=[...document.querySelectorAll('#classList input:checked')].map(item=>item.value);
    else if (input.type==='checkbox') value=input.checked;
    else if (input.type==='number') value=Number(input.value);
    else value=input.value;
    (trackerNames.has(name)?data.updates:data)[name]=value;
  }
  return data;
}
async function start() {
  $('message').textContent=''; $('run').disabled=true; $('result').replaceChildren();
  try {
    const response=await request('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(collect())});
    $('jobCard').hidden=false; poll(response.job);
  } catch(error) {$('message').textContent=error.message; $('run').disabled=false;}
}
async function poll(id) {
  try {
    const job=await request('/api/jobs/'+id);
    $('progress').value=job.progress || 0; $('stage').textContent=job.stage;
    if (job.status==='done') {
      $('run').disabled=false;
      const result=$('result');
      const summary=document.createElement('p'); summary.textContent=tr('completed',{n:Math.round(job.result.elapsed_seconds || 0)}); result.append(summary);
      const list=document.createElement('ul');
      for (const [name,value] of Object.entries(job.result.paths)) for (const path of (Array.isArray(value)?value:[value])) {
        const item=document.createElement('li'); item.textContent=`${label(name)}: ${path}`; list.append(item);
      }
      result.append(list);
      if (job.result.summary) {const pre=document.createElement('pre'); pre.textContent=JSON.stringify(job.result.summary,null,2); result.append(pre);}
    } else if (job.status==='error') {$('run').disabled=false; $('message').textContent=job.error;}
    else setTimeout(()=>poll(id),1000);
  } catch(error) {$('run').disabled=false; $('message').textContent=error.message;}
}
function showPreview(path){const card=$('previewCard');const image=$('thumbnail');if(!/\.(mp4|mov|avi|mkv|webm|m4v)$/i.test(path)){card.hidden=true;image.removeAttribute('src');return;}card.hidden=false;$('previewName').textContent=path.split(/[\\/]/).pop();image.alt=tr('preview');image.src='/api/thumbnail?path='+encodeURIComponent(path);image.onerror=()=>{image.removeAttribute('src');image.alt=tr('previewError');};}
init().catch(error=>$('message').textContent=error.message);
