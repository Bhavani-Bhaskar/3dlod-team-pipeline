/* Unified navigation around the existing reviewer and specialist tools. */
(() => {
  const names={workspace:'Workspace',configure:'Configure',prepare:'Prepare',annotate:'Annotate',
    review:'Review',augment:'Augment',validate:'Validate',export:'Export'};
  const nav=document.createElement('nav');nav.className='workflow-nav';nav.setAttribute('aria-label','Workflow stages');
  const stage=document.createElement('div');stage.id='workflowStage';stage.className='workflow-stage';stage.hidden=true;
  $('appHeader').after(nav);$('portal').after(stage);
  let active='workspace',exportTicket=0,stageTicket=0;
  const element=(tag,text,cls)=>{const node=document.createElement(tag);if(text!=null)node.textContent=text;if(cls)node.className=cls;return node};
  const append=(parent,...children)=>{parent.append(...children);return parent};
  const button=(label,action,cls='ghost')=>{const node=element('button',label,cls);node.type='button';node.onclick=action;return node};
  const link=(label,url)=>{const node=element('a',label);node.href=url;return node};
  const panel=(title,description)=>{const node=element('article',null,'workflow-panel');append(node,element('h3',title),element('p',description));return node};
  const note=(text,good=false)=>element('div',text,'workflow-note'+(good?' workflow-good':''));
  const grid=()=>element('div',null,'workflow-grid');
  const selected=()=>selectedDataset||'';
  const request=async url=>(await api(url)).json();
  const header=(title,intro)=>{const inner=element('div',null,'workflow-inner');append(inner,element('div',selected()||'Dataset workflow','eyebrow'),element('h2',title),element('p',intro,'workflow-intro'));stage.replaceChildren(inner);return inner};
  const showError=(inner,error)=>inner.append(note(error.message||String(error)));
  const sync=mode=>{active=mode;nav.hidden=!auth;for(const child of nav.children){child.classList.toggle('active',child.dataset.stage===mode);child.setAttribute('aria-current',child.dataset.stage===mode?'step':'false')}};
  const ensureDataset=async()=>{if(selected())return true;await showCatalog();$('foot').textContent='Choose a dataset to continue through the workflow.';sync('workspace');return false};
  const showStage=async mode=>{
    if(!names[mode])return;
    const ticket=++stageTicket;
    if(!$('workspace').hidden){
      if(dirty){message('Save the frame or return to Recordings and discard your unsaved edits before changing stages.');return}
      await $('back').onclick();
      if(ticket!==stageTicket)return;
      if(!$('workspace').hidden)return;
    }
    exportTicket++;
    if(mode==='workspace'){stage.hidden=true;await showCatalog();sync('workspace');return}
    if(!await ensureDataset())return;
    if(ticket!==stageTicket)return;
    sync(mode);$('portal').hidden=true;stage.hidden=false;$('foot').textContent=`${selected()} · ${names[mode]} stage`;
    if(mode==='annotate'){stage.hidden=true;await showRecordings(selected());return}
    try{
      if(mode==='configure')await renderConfigure(ticket);
      else if(mode==='prepare')await renderPrepare(ticket);
      else if(mode==='review')await renderReview(ticket);
      else if(mode==='augment')await renderAugment(ticket);
      else if(mode==='validate')await renderValidation(false,ticket);
      else if(mode==='export')await renderValidation(true,ticket);
    }catch(error){if(ticket!==stageTicket||active!==mode)return;const inner=header(names[mode],'The selected dataset needs attention before this stage can continue.');showError(inner,error)}
  };
  for(const [key,label] of Object.entries(names)){
    const item=button(label,()=>showStage(key));item.dataset.stage=key;nav.append(item)
  }
  nav.hidden=!auth;

  async function renderConfigure(ticket){
    const detail=await request('/api/datasets/'+encodeURIComponent(selected())+'/topics');
    if(ticket!==stageTicket||active!=='configure')return;
    const inner=header('Dataset configuration','Confirm the sensor topics and processing context before making labels. The existing prepared run remains protected.');
    const cards=grid();inner.append(cards);
    const lidar=panel('LiDAR input',detail.selected_topics?.lidar||'Choose a PointCloud2 topic to begin.');
    lidar.append(element('span',detail.topics.filter(t=>t.schema==='sensor_msgs/msg/PointCloud2').length+' available point cloud topics','metric'));
    const camera=panel('Optional camera',detail.selected_topics?.image||'LiDAR-only review and export are supported; a camera is not required.');
    camera.append(element('span',detail.topics.filter(t=>t.schema==='sensor_msgs/msg/Image').length+' image topics','metric'));
    const run=panel('Processing run',detail.state==='ready'?'Prepared frames are immutable. Use a new dataset or cache version to change topics safely.':'Topic selection starts extraction and frame preparation.');
    append(cards,lidar,camera,run);
    const actions=element('div',null,'workflow-action');inner.append(actions);
    if(detail.state==='needs_topics'||detail.state==='attention')actions.append(button('Select ROS topics',()=>{stage.hidden=true;renderTopicSetup(detail)},'primary'));
    const parameterButton=button('Processing parameter preview',()=>{stage.hidden=true;showParameterControl()},'ghost');
    parameterButton.disabled=!detail.recordings.some(item=>item.preparation?.state==='ready');
    parameterButton.title=parameterButton.disabled?'Prepare a recording before previewing parameters':'';
    actions.append(parameterButton);
    actions.append(button('Continue to preparation',()=>showStage('prepare'),'primary'));
    const advanced=element('details');append(advanced,element('summary','Advanced configuration and explanations'),element('p','The parameter preview uses the real ground removal, DBSCAN, and box proposal pipeline in memory. Preview changes do not rewrite prepared frames or reviews. To make new settings permanent, prepare a separate dataset/cache version.'));inner.append(advanced);
  }

  async function renderPrepare(ticket){
    const detail=await request('/api/datasets/'+encodeURIComponent(selected())+'/topics');
    if(ticket!==stageTicket||active!=='prepare')return;
    const inner=header('Preprocessing','Track extraction and frame preparation for each MCAP recording. No upload is needed; datasets are discovered from local folders.');
    const cards=grid();inner.append(cards);
    for(const item of detail.recordings){const state=item.preparation||{},card=panel(item.name,state.error||state.state?.replaceAll('_',' ')||'Unknown');
      card.append(element('span',`${state.processed||0} frames prepared`,'metric'));cards.append(card)}
    const action=element('div',null,'workflow-action');append(action,button('Refresh status',()=>renderPrepare(ticket)),button('Open recordings',()=>showStage('annotate'),'primary'));inner.append(action);
    if(detail.state==='preparing')setTimeout(()=>{if(ticket===stageTicket&&active==='prepare')renderPrepare(ticket).catch(()=>{})},2500);
  }

  async function renderReview(ticket){
    const data=await request('/api/recordings?dataset='+encodeURIComponent(selected()));
    if(ticket!==stageTicket||active!=='review')return;
    const inner=header('Annotation review','Inspect pedestrian and tree labels together. Pending proposals, propagated boxes, and ambiguous tree structures require an explicit decision before a frame is complete.');
    const cards=grid();inner.append(cards);
    for(const item of data.recordings){const card=panel(item.name,`${item.reviewed||0} reviewed · ${item.remaining??'—'} remaining`);
      card.append(element('span',`${item.total??'—'} prepared frames`,'metric'));
      const open=button('Open frame review',()=>openRecording(item.id),'primary');open.disabled=item.preparation.state!=='ready';card.append(open);cards.append(card)}
    const tools=panel('Tree candidate triage','A candidate that passes automatic structure filters is still only a proposal. Review its points and geometry before using it in training.');
    append(tools,link('Open candidate gallery','/tree-gallery'),link('Inspect bottom-up structure','/tree-structure'));inner.append(tools);
    const queue=panel('Frame review queue','Prioritized carried boxes, uncertain geometry, tree proposals, and other incomplete frames across this dataset.');
    const queueBody=element('div');queue.append(queueBody);inner.append(queue);
    const loadQueue=async page=>{
      queueBody.replaceChildren(element('p','Loading review queue…'));
      try{
        const result=await request('/api/workflow/review-queue?dataset='+encodeURIComponent(selected())+'&page='+page);
        if(ticket!==stageTicket||active!=='review')return;
        queueBody.replaceChildren(element('p',`${result.total} frames awaiting explicit review · page ${result.page} of ${result.pages}`));
        const list=element('ul',null,'workflow-list');queueBody.append(list);
        for(const item of result.items){const line=element('li');const description=element('span',`${item.recording} · frame ${item.frame} · ${item.issues.join(', ')} · ${item.pending_boxes} pending`);
          const open=button(item.claim&&item.claim.name!==username?'Locked':'Inspect frame',()=>openRecording(item.record,item.index),'primary');
          open.disabled=!!item.claim&&item.claim.name!==username;line.append(description,open);list.append(line)}
        const actions=element('div',null,'workflow-action');
        const previous=button('Previous page',()=>loadQueue(page-1));previous.disabled=page<=1;
        const next=button('Next page',()=>loadQueue(page+1));next.disabled=page>=result.pages;
        actions.append(previous,next);queueBody.append(actions);
      }catch(error){queueBody.replaceChildren(note(error.message))}
    };
    await loadQueue(1);
    inner.append(note('Completion never auto-accepts a pending box. Use Accept, Reject, or Delete for each proposal.',true));
  }

  async function renderAugment(ticket){
    const [data,history]=await Promise.all([request('/api/tree-audit/candidates'),request('/api/workflow/exports?dataset='+encodeURIComponent(selected()))]);
    if(ticket!==stageTicket||active!=='augment')return;
    const own=data.candidates.filter(item=>item.dataset===selected());
    const approved=own.filter(item=>item.status==='approved').length;
    const inner=header('Tree exemplar curation and augmentation','Inspect individual tree geometry before an exemplar can be used for sensor-aware copy-paste. Training frames only; validation and test must remain untouched.');
    const cards=grid();inner.append(cards);
    const eligible=panel('Human-approved exemplars','Approval is separate from frame review and separate from automatic gallery filtering.');eligible.append(element('span',String(approved),'metric'));eligible.append(link('Audit tree exemplars','/tree-audit'));cards.append(eligible);
    const pending=panel('Candidates awaiting exemplar audit','Only reviewed, accepted Trees boxes should be eligible for individual approval.');pending.append(element('span',String(own.filter(item=>item.status==='pending').length),'metric'),link('Open tree candidate gallery','/tree-gallery'));cards.append(pending);
    const exports=history.exports||[];
    const run=panel('Sensor-aware training-only augmentation','Choose a reviewed export made after exemplar approval. Only approved Trees from its training split can be inserted; validation and test remain unchanged.');
    if(exports.length){
      const choice=element('select');choice.setAttribute('aria-label','Training export');
      choice.replaceChildren(...exports.map(item=>new Option(`${item.id} · ${item.frames} frames · ${item.approved_exemplars} approved exemplars`,item.id)));
      const countLabel=element('label','Trees per training frame');const count=element('input');count.type='number';count.min='0';count.max='5';count.value='1';countLabel.append(count);
      const status=element('p','', 'workflow-message');
      const start=button('Create augmented copy',async()=>{
        start.disabled=true;status.textContent='Queuing augmentation…';
        try{const response=await(await api('/api/workflow/augment',{method:'POST',body:JSON.stringify({export_id:choice.value,num_trees_per_frame:Number(count.value)})})).json();
          const ticket=++exportTicket;const poll=async()=>{if(ticket!==exportTicket)return;const job=await request('/api/workflow/augment/'+response.job_id);
            status.textContent=job.state==='ready'?`Augmented copy ready: ${job.path} · ${job.result.augmented_train_frames} train frames changed`:job.state==='failed'?`Augmentation stopped: ${job.error}`:`Processing ${job.processed||0}/${job.total||'?'} frames…`;
            if(job.state==='ready'||job.state==='failed'){start.disabled=false;return}setTimeout(()=>poll().catch(error=>status.textContent=error.message),1200)};await poll();
        }catch(error){status.textContent=error.message;start.disabled=false}
      },'primary');
      append(run,choice,countLabel,start,status);
    }else run.append(element('p','No versioned training export exists yet. Validate and export reviewed frames first.'));
    inner.append(run);
    inner.append(note('A tree gallery CSV is not an exemplar approval. If an export shows zero approved exemplars, complete frame review and individual exemplar audit, then create a new export.'));
    const advanced=element('details');append(advanced,element('summary','How sensor-aware copy-paste protects training quality'),element('p','It preserves a tree’s visible geometry and sensor-relative orientation, aligns its base to local ground, reduces density with range, and removes only background returns occluded by the inserted tree. Use approved exemplars and training frames only.'));inner.append(advanced);
  }

  async function renderValidation(forExport,ticket){
    const inner=header(forExport?'Training dataset export':'Dataset validation',forExport?'Create a versioned LiDAR-native package from completed reviews only. Fine-tuning remains in the existing GPU notebook.':'Check reviewed-label counts, recording-block splits, and boundary buffers before exporting.');
    const settings=element('div',null,'workflow-action');const bufferLabel=element('label','Boundary buffer (frames per side)');const buffer=element('input');buffer.type='number';buffer.min='0';buffer.max='500';buffer.value='20';bufferLabel.append(buffer);settings.append(bufferLabel,button('Recheck',()=>loadPreview()));inner.append(settings);
    const results=element('div');inner.append(results);
    async function loadPreview(){
      results.replaceChildren(element('p','Checking completed reviews…','subtle'));
      try{
        const data=await request('/api/workflow/preview?dataset='+encodeURIComponent(selected())+'&buffer_frames='+encodeURIComponent(buffer.value));
        if(ticket!==stageTicket||active!==(forExport?'export':'validate'))return;
        results.replaceChildren();const cards=grid();results.append(cards);
        for(const part of ['train','validation','test']){const value=data.counts[part],card=panel(part[0].toUpperCase()+part.slice(1),data.split[part].length+' whole recording(s)');
          card.append(element('span',String(value.frames)+' frames','metric'));
          card.append(element('p',data.classes.map(name=>`${name}: ${value.boxes[name]||0}`).join(' · ')));cards.append(card)}
        const summary=panel('Quality and provenance',`${data.buffered_frames} boundary frames excluded · ${data.unreviewed_or_excluded_frames} frames not yet eligible`);
        summary.append(element('p',`${data.approved_tree_exemplars} individually approved tree exemplars`));results.append(summary);
        for(const warning of data.warnings)results.append(note(warning));
        const details=element('details');const list=element('ul');for(const part of ['train','validation','test'])list.append(element('li',part+': '+data.split[part].join(', ')));
        append(details,element('summary','Recording split and export policy'),list,element('p','Only completed reviews are exported. Each recording stays in one split. Frames on both sides of train/held-out borders are removed. Tree gallery CSV rows are proposals, not approved annotations.'));results.append(details);
        if(forExport){
          const action=button('Create versioned export',async()=>{
            action.disabled=true;const status=element('p','Queuing export…','workflow-message');results.append(status);
            try{const job=await(await api('/api/workflow/export',{method:'POST',body:JSON.stringify({dataset:selected(),split:data.split,buffer_frames:Number(buffer.value)})})).json();
              const ticket=++exportTicket;const poll=async()=>{if(ticket!==exportTicket)return;const current=await request('/api/workflow/export/'+job.job_id);
                status.textContent=current.state==='ready'?`Export ready: ${current.path}`:current.state==='failed'?`Export failed: ${current.error}`:`Exporting ${current.processed||0}/${current.total||'?'} frames…`;
                if(current.state==='ready'||current.state==='failed'){action.disabled=false;return}setTimeout(()=>poll().catch(error=>status.textContent=error.message),1200)};await poll();
            }catch(error){status.textContent=error.message;action.disabled=false}
          },'primary');
          if(data.warnings.some(w=>w.includes('no completed frames')))action.disabled=true;
          results.append(action,note('The package contains only reviewed Pedestrian and Trees labels. It is not automatically augmented. The exported split manifest must be used by the training notebook.'));
        }
      }catch(error){results.replaceChildren(note(error.message||String(error)))}
    }
    await loadPreview();
  }

  const originalCatalog=showCatalog;
  showCatalog=async(...args)=>{const result=await originalCatalog(...args);stage.hidden=true;nav.hidden=!auth;sync('workspace');return result};
  const originalRecordings=showRecordings;
  showRecordings=async(...args)=>{const result=await originalRecordings(...args);stage.hidden=true;nav.hidden=!auth;sync($('topicSetupView').hidden?$('preparationView').hidden?'annotate':'prepare':'configure');return result};
  const originalOpen=openRecording;
  openRecording=async(...args)=>{stage.hidden=true;sync('annotate');return originalOpen(...args)};
  const importPanel=element('details');importPanel.id='workflowImports';importPanel.hidden=true;
  importPanel.append(element('summary','Historical label suggestions'));
  $('sidebar').insertBefore(importPanel,$('bulk'));
  const originalLoad=load;
  load=async(...args)=>{
    importPanel.hidden=true;importPanel.replaceChildren(element('summary','Historical label suggestions'));
    const result=await originalLoad(...args);
    if(!record||!recordingId)return result;
    const ticket=generation,frame=index,key=recordingId;
    try{
      const data=await request('/api/workflow/imports/'+key+'/'+frame);
      if(ticket!==generation||frame!==index||key!==recordingId)return result;
      const present=new Set(record.objects.map(box=>box.id));
      const suggestions=data.suggestions.filter(box=>!present.has(box.id)&&manifest.config.classes.includes(box.class));
      if(!suggestions.length)return result;
      importPanel.hidden=false;
      importPanel.replaceChildren(element('summary',`${suggestions.length} historical suggestions · review before saving`));
      importPanel.append(element('p',`${data.pedestrians} timestamp-verified historical pedestrians; ${data.trees} automatically filtered tree candidates. Neither is accepted in this processing run yet.`));
      for(const className of ['Pedestrian','Trees']){
        const matching=suggestions.filter(box=>box.class===className);
        if(!matching.length)continue;
        const action=button(`Add ${matching.length} ${className} suggestion${matching.length===1?'':'s'} as pending`,()=>{
          const existing=new Set(record.objects.map(box=>box.id));
          const fresh=matching.filter(box=>!existing.has(box.id));
          record.objects.push(...fresh.map(box=>structuredClone(box)));
          changed();renderEditor();draw();
          action.disabled=true;
          message(`${fresh.length} ${className} suggestion${fresh.length===1?'':'s'} added as pending. Inspect each box and choose Accept, Reject, or Delete.`);
        });
        importPanel.append(action);
      }
    }catch(error){
      if(ticket===generation){importPanel.hidden=false;importPanel.append(element('p','Historical suggestions unavailable: '+error.message))}
    }
    return result;
  };
  if(auth)sync('workspace');
})();
