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
const playing=async s=>page.waitForFunction(s=>active===s&&!players[s].paused&&players[s].currentTime>0,s);
await click('#playA');await playing('A');await click('#switch');await playing('B');await click('#playB');
await click('#match');assert(await page.evaluate(()=>Object.values(players).some(p=>p.volume<1)));
await click('#playS');await playing('S');await click('#playT');await playing('T');
await click('#tokens button:nth-child(20)');await page.waitForFunction(()=>loop!==null);
await click('#switch');await page.waitForFunction(()=>master(active,players[active].currentTime)>=loop.start);
await click('#clear');await page.evaluate(()=>halt());
await page.selectOption('#art','11');await click('#output');assert((await page.innerText('#legend')).includes('Model inputs'));
await click('#output');assert((await page.innerText('#legend')).includes('Re-encoded'));
await click('#trace');await page.waitForFunction(()=>position>1);
await page.evaluate(()=>halt());
for(const name of await page.evaluate(()=>Object.keys(item.tracks))){
 await page.selectOption('#methodA',name);
 assert.equal(await page.evaluate(()=>tracks.A),name)
}
await click('#blind');assert(!await page.isVisible('#focus'));assert(!await page.isVisible('#methodA'));
assert(!await page.isVisible('#A .metrics'));assert(!await page.isVisible('#B .roles'));
assert(await page.evaluate(()=>!!item.tracks.swap||uid('S').endsWith('_enroll')));
await click('#shuffle');await click('#playS');await playing('S');
await click('input[name="Aaccent"][value="4"]');await click('input[name="Bvoice"][value="3"]');
await page.fill('#notes','Clear, "test"');await click('#save');
await click('#reveal');assert(await page.isVisible('#focus'));
const dl=page.waitForEvent('download');await click('#export');const file=await dl;
const csv=fs.readFileSync(await file.path(),'utf8');
assert(csv.includes('"blind"')&&csv.includes('"Clear, ""test"""')&&csv.split('\n').length===3);
await click('#labeled');
const contexts=await page.evaluate(()=>sets.length);
const files=await page.evaluate(()=>Object.keys(sounds).length);
if(!preview){
 assert.equal(contexts,20);assert.equal(await page.locator('#direction option').count(),12);
 await page.selectOption('#speaker',{index:1});assert.equal(await page.evaluate(()=>item.sp),'english7');
 await page.selectOption('#sentence',{index:0});assert.equal(await page.evaluate(()=>item.sp),'english10');
}
for(let i=0;i<contexts;i++){
 await page.waitForFunction(()=>Object.values(players).every(p=>p.readyState>=2));
 assert.equal(await page.locator('.card .metrics').count(),2);
 assert(await page.evaluate(()=>item.phones.length>=30&&$('trace').width>0));
 await click('#next')
}
assert.equal(await page.evaluate(()=>idx),0);
await page.reload();await page.waitForFunction(()=>ratings.length===2);
await page.setViewportSize({width:380,height:820});await page.screenshot({path:'private/mobile.png',fullPage:true});
assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
assert.deepEqual(errors,[]);console.log('Offline · playback, switching, looping, trajectory, voice reference, masking, revealing, CSV, mobile passed');
console.log(contexts,'contexts,',files,'files · navigation, metrics and storage passed');
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
