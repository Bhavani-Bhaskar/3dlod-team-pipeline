const byId=id=>document.getElementById(id);
async function load(){
  const response=await fetch('/api/team-progress',{credentials:'same-origin'});
  if(response.status===401){location.href='/';return}
  const data=await response.json();if(!response.ok)throw Error(data.detail||'Could not load team progress');
  byId('started').textContent='Counting started '+new Date(data.started_at*1000).toLocaleString()+'. Earlier reviews are not included.';
  byId('total').textContent=`${data.total} completed frame${data.total===1?'':'s'}`;
  const maximum=Math.max(1,...data.members.map(member=>member.completed));
  const container=byId('members');container.replaceChildren();
  for(const member of data.members){
    const card=document.createElement('div');card.className='member';
    const identity=document.createElement('div');const name=document.createElement('strong');name.textContent=member.name;
    const status=document.createElement('div');status.className='muted';status.textContent=member.enabled?'Active':'Disabled';identity.append(name,status);
    const bar=document.createElement('div');bar.className='bar';const fill=document.createElement('div');fill.className='fill';fill.style.width=(100*member.completed/maximum)+'%';bar.append(fill);
    const count=document.createElement('div');count.className='count';count.textContent=member.completed;
    const detail=document.createElement('div');detail.className='detail';const recordings=Object.entries(member.recordings).map(([record,n])=>`${record}: ${n}`).join(' · ');
    detail.textContent=recordings||'No completed frames since counting started';card.append(identity,bar,count,detail);container.append(card);
  }
}
const refresh=()=>load().catch(error=>byId('message').textContent=error.message);
refresh();setInterval(refresh,10000);
