// Playwright with Chromium. All requests except the self-contained file are blocked.
const {chromium}=require('playwright'), assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url'), fs=require('node:fs');
(async()=>{
const preview=process.argv.includes('--preview');
const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/chromium',headless:true,args:['--disable-dev-shm-usage','--disable-gpu']});
try{
const context=await browser.newContext({viewport:{width:1260,height:975},offline:true});
const page=await context.newPage(),errors=[];
page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
const filePath=preview?'private/preview.html':'listening.html';
if(process.argv.includes('--memory')){
 const html=fs.readFileSync(filePath);
 await page.route('https://offline.invalid/',route=>route.fulfill({body:html,contentType:'text/html; charset=utf-8'}));
 await page.goto('https://offline.invalid/');
 console.log('In-memory HTML, offline context');
}else await page.goto(pathToFileURL(filePath).href);
await page.waitForSelector('#playA');
await page.screenshot({path:'private/desktop.png'});
const click=async s=>page.locator(s).first().click();
const active=async s=>page.waitForFunction(s=>active===s && !players[s].paused && players[s].currentTime>0,s);
await click('#playA');await active('A');await click('#switch');await active('B');await click('#playB');
await click('#match');assert(await page.evaluate(()=>Object.values(players).some(p=>p.volume<1)));
await click('#S button');await active('S');await click('#T button');await active('T');
await click('#tokens .hit');await page.waitForFunction(()=>loop!==null);
await click('#switch');await page.waitForFunction(()=>players[active].currentTime>=loop.start);
await click('#clear');await page.evaluate(()=>halt());
for(const name of ['identity','phone','selective','matched','global']){
 await page.selectOption('#methodA',name);
 if(name!=='identity')await click('#A [data-step="50"]');
 assert.equal(await page.evaluate(()=>tracks.A),name==='identity'?'identity_0':name+'_50')
}
await click('#blind');assert(!await page.isVisible('#focus'));assert(!await page.isVisible('#methodA'));
assert(!await page.isVisible('#A .metrics'));await click('#shuffle');
await click('input[name="Aaccent"][value="4"]');await click('input[name="Bvoice"][value="3"]');
await page.fill('#notes','Clear, "test"');await click('#save');
await click('#reveal');assert(await page.isVisible('#focus'));
const dl=page.waitForEvent('download');await click('#export');const file=await dl;
const csv=fs.readFileSync(await file.path(),'utf8');
assert(csv.includes('"blind"')&&csv.includes('"Clear, ""test"""')&&csv.split('\n').length===3);
await click('#labeled');
if(!preview){
 assert.equal(await page.locator('#direction option').count(),6);
 assert.equal(await page.evaluate(()=>Object.keys(sounds).length),268);
 for(let i=0;i<15;i++){
   assert.equal(await page.evaluate(()=>Object.keys(item.tracks).length),17);
   await page.waitForFunction(()=>Object.values(players).every(p=>p.readyState>=2));
   assert.equal(await page.locator('.card .metrics').count(),2);
   if(await page.isVisible('#target')) await page.selectOption('#target','1');
   await click('#next')
 }
 assert.equal(await page.evaluate(()=>idx),0);
 await page.reload();await page.waitForFunction(()=>ratings.length===2)
}
await page.setViewportSize({width:380,height:820});await page.screenshot({path:'private/mobile.png',fullPage:true});
assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
assert.deepEqual(errors,[]);console.log('Offline file passed · playback, switching, loops, masking, reveal, methods, loudness, ratings, CSV, mobile');
if(!preview)console.log('15 panels · 268 files · navigation, metrics and storage passed');
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
