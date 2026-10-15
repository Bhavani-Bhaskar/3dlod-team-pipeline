const accounts=document.getElementById('accounts'),message=document.getElementById('message');
function addRow(){
  if(accounts.children.length>=50){message.textContent='A maximum of 50 users can be created at once.';return}
  const row=document.createElement('div');row.className='account';
  const userLabel=document.createElement('label');userLabel.textContent='Username';const username=document.createElement('input');username.required=true;username.maxLength=60;username.autocomplete='off';username.placeholder='reviewer-name';userLabel.append(username);
  const passwordLabel=document.createElement('label');passwordLabel.textContent='Temporary password (12+ characters)';const password=document.createElement('input');password.required=true;password.type='password';password.minLength=12;password.maxLength=512;password.autocomplete='new-password';passwordLabel.append(password);
  const remove=document.createElement('button');remove.type='button';remove.className='remove';remove.textContent='Remove';remove.onclick=()=>{if(accounts.children.length>1)row.remove()};
  row.append(userLabel,passwordLabel,remove);accounts.append(row);username.focus();
}
document.getElementById('add').onclick=addRow;
document.getElementById('form').onsubmit=async event=>{
  event.preventDefault();message.textContent='Creating users…';
  const rows=[...accounts.children];const payload={accounts:rows.map(row=>({username:row.querySelector('input:not([type=password])').value.trim(),password:row.querySelector('input[type=password]').value}))};
  try{const response=await fetch('/api/users/bulk',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});if(response.status===401){location.href='/';return}const data=await response.json();if(!response.ok)throw Error(data.detail||'Could not create users');message.textContent=`Created ${data.created.length} user${data.created.length===1?'':'s'}: ${data.created.join(', ')}`;accounts.replaceChildren();addRow()}catch(error){message.textContent=error.message}
};
addRow();
