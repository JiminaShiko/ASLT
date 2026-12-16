(() => {
  const board = document.querySelector(".contact-board");
  if (!board) return;
  document.querySelector(".contact-page-head a").addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    // The dashboard pushes a history entry per page, so Back returns to the page
    // the reader came from; a direct visit falls back to the translation home.
    if (window.history.state) {
      window.history.back();
      return;
    }
    const translation = document.querySelector('.dock-circle-btn[data-page-link="translation"]');
    if (translation) translation.click();
    else window.location.assign("/home?page=translation");
  });
  const notes = [...board.querySelectorAll(".contact-note")];
  const threads = board.querySelector(".contact-threads");
  const lines = threads.querySelectorAll("line");
  const pinHeads = threads.querySelectorAll("use");
  const offsets = notes.map(() => ({x:0, y:0}));
  const pins = notes.map(note => note.querySelector(".contact-pin"));
  const cardOrder = notes.filter(note => !note.classList.contains("contact-letter"));
  function bringForward(note) {
    const index = cardOrder.indexOf(note);
    if (index === -1) return;
    cardOrder.splice(index, 1);
    cardOrder.push(note);
    cardOrder.forEach((card, index) => { card.style.zIndex = index + 1; });
  }
  function connect() {
    const bounds = board.getBoundingClientRect();
    const points = pins.map(pin => {
      const r = pin.getBoundingClientRect();
      return [r.left + r.width/2 - bounds.left, r.top + r.height/2 - bounds.top];
    });
    pinHeads.forEach((head, i) => {
      head.setAttribute("x", points[i][0]);
      head.setAttribute("y", points[i][1]);
    });
    lines.forEach((line, i) => {
      ["x1","y1","x2","y2"].forEach((key,j) => line.setAttribute(key,[...points[0],...points[i+1]][j]));
    });
  }
  function move(i, dx, dy) {
    const box = board.getBoundingClientRect(), rect = notes[i].getBoundingClientRect();
    const pos = offsets[i];
    pos.x += Math.max(box.left-rect.left, Math.min(dx,box.right-rect.right));
    pos.y += Math.max(box.top-rect.top, Math.min(dy,box.bottom-rect.bottom));
    notes[i].style.setProperty("--dx", pos.x+"px");
    notes[i].style.setProperty("--dy", pos.y+"px");
    connect();
  }
  pins.forEach((pin,i) => {
    let drag;
    pin.onpointerdown = e => {
      if (!e.isPrimary || e.button !== 0) return;
      bringForward(notes[i]);
      pin.setPointerCapture(e.pointerId);
      drag=[e.clientX,e.clientY];
    };
    pin.onpointermove=e=>{
      if (!drag || !pin.hasPointerCapture(e.pointerId)) return;
      move(i,e.clientX-drag[0],e.clientY-drag[1]);
      drag=[e.clientX,e.clientY];
    };
    pin.onlostpointercapture=()=>{drag=null;};
    pin.onkeydown=e=>{
      const step={ArrowUp:[0,-12],ArrowDown:[0,12],ArrowLeft:[-12,0],ArrowRight:[12,0]}[e.key];
      if(step){e.preventDefault();bringForward(notes[i]);move(i,...step);}
    };
  });
  const observer = new ResizeObserver(()=>notes.forEach((_,i)=>move(i,0,0)));
  observer.observe(board);
  notes.forEach(note=>observer.observe(note));
  connect();
  const form = board.querySelector("form"), send = form.querySelector("button"), status = form.querySelector("output");
  let token = crypto.randomUUID();
  form.onsubmit=async e=>{
    e.preventDefault();
    if(send.disabled)return;
    const files=[...form.elements.files.files];
    if(files.length>3 || files.some(f=>f.size>8*1024*1024) || files.reduce((n,f)=>n+f.size,0)>12*1024*1024){
      status.textContent="Choose up to three files within the size limits.";return;
    }
    const body=new FormData(form);
    body.set("token",token);
    send.disabled=true;send.setAttribute("aria-busy","true");status.textContent="";
    try{
      const res=await fetch("/api/contact",{method:"POST",headers:{"X-Signrest-Request":"contact"},body});
      const data=await res.json().catch(()=>({}));
      if(!res.ok)throw Error(data.error || "Could not send your message. Please retry.");
      form.reset();
      token=crypto.randomUUID();
      if (board.isConnected) {
        window.SignrestInform.show("Your message was sent.", {image: "/assets/images/green_element_17.png", compactArt: true});
      }
    }catch(err){status.textContent=err.message;}
    finally{send.disabled=false;send.removeAttribute("aria-busy");}
  };
})();