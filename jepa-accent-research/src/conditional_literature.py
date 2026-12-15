"""Focused prompt/adapter bibliography capture; preserve failed lookups."""
import datetime,hashlib,json,re,xml.etree.ElementTree as ET
from pathlib import Path
import httpx


def main():
    root=Path('results/tlp07/literature');root.mkdir(parents=True,exist_ok=True);records=[]
    with httpx.Client(follow_redirects=True,timeout=30) as client:
        for identifier in ([] if __import__('sys').argv[-1]=='venues' else ['2106.09685','2101.00190','2104.08691','2203.16773','2203.12119','2204.09224','2306.15687']):
            url='https://huggingface.co/api/papers/'+identifier;r=client.get(url)
            row=dict(id=identifier,url=url,status=r.status_code,retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            if r.status_code==200:
                j=r.json();row.update({k:j.get(k) for k in ['title','publishedAt','summary']});row['authors']=[x['name'] for x in j.get('authors',[])]
            records.append(row);print(identifier,r.status_code,row.get('title','unavailable'))
        for name,url in [
            ('lora-primary','https://raw.githubusercontent.com/microsoft/LoRA/main/README.md'),
            ('speechprompt-primary','https://raw.githubusercontent.com/ga642381/SpeechPrompt/main/README.md'),
            ('prefix-venue','https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/2021.acl.xml'),
            ('prompt-venue','https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/2021.emnlp.xml')]:
            if __import__('sys').argv[-1]=='venues' and not name.endswith('-venue'):continue
            target=root/(name+'.txt')
            if target.exists() and name.endswith('-venue'):
                prior=root/(name+'-initial.txt')
                if not prior.exists():target.rename(prior)
            r=client.get(url);text=r.text
            if name.endswith('-venue') and r.status_code==200:
                tree=ET.fromstring(text);matches=[]
                for volume in tree.findall('volume'):
                    for paper in volume.findall('paper'):
                        title=''.join(paper.find('title').itertext()) if paper.find('title') is not None else ''
                        if 'Prefix-Tuning' in title or 'Power of Scale for Parameter-Efficient Prompt Tuning' in title:
                            matches.append(ET.tostring(paper,encoding='unicode'))
                    if matches:
                        book=volume.find('meta');text=(ET.tostring(book,encoding='unicode') if book is not None else '')+'\n'+'\n'.join(matches);break
                assert matches,'Expected verified paper absent from venue source'
            text=re.sub(r'(https?://[^\s)<>?]+)\?[^\s)<>]+',r'\1',text)
            (root/(name+'.txt')).write_text('URL: '+url+'\nHTTP: '+str(r.status_code)+'\nretrieved UTC: '+datetime.datetime.now(datetime.timezone.utc).isoformat()+'\nresponse SHA256: '+hashlib.sha256(r.content).hexdigest()+'\n'+text)
    if records:(root/'papers.txt').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':main()
