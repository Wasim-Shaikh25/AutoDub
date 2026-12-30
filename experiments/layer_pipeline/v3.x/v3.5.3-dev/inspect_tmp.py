
import json,csv
d=json.load(open('dry_run_v353.json'))
p=json.load(open('char_stems_proto.json'))
def short(x,n=500):
 s=json.dumps(x,ensure_ascii=False)
 return s if len(s)<=n else s[:n]+'...'
for sc in ['party','dash']:
 print('=====',sc)
 for b in d[sc]['bg_decisions_v353']:
  print('BG',b['dialogue_id'],b['start'],b['end'],b['keep'],b['reason'])
 for l in d[sc]['lines']:
  print('LINE',l['dialogue_id'],'keys extra:', [k for k in l if k not in d['party']['lines'][0]])
 print('COMPARE',short(p[sc]['line_compare'][0] if isinstance(p[sc]['line_compare'],list) and p[sc]['line_compare'] else p[sc]['line_compare'],1000))
 old=json.load(open(f'../v352/layered_sync_report_mc352_{sc}.json'))
 for l in old['segments']:
  print('OLD',short({k:v for k,v in l.items() if k in ['dialogue_id','character_id','locked_anchor','start','end','ko_active_start','ko_active_end','ref_text','tts_text','orig_gender','dub_gender','src_f0_hz','orig_f0_hz','meaning_gate_pass','meaning_verdict'] or 'gender' in k},700))
 print('PRESENCE',short(d[sc]['bg_presence'],500))
for k in ['name_map','name_apply_examples','meaning_gate']:
 print('=====',k,short(d[k],2200))
print('levels type',type(d['levels']),list(d['levels']) if isinstance(d['levels'],dict) else '')
print(open('../debug_mc_v352/per_line_findings.csv').read()[:3500])
