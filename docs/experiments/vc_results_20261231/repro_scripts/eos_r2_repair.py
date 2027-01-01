from pathlib import Path
p=Path('code/proposed_modules/backbone_simulsense.py')
s=p.read_text()
target='            for _step in range(max_new_tokens):'
assert s.count(target)==1
p.write_text(s.replace(target,'''            trace = getattr(self, "_eos_prefill_trace", None)
            if trace is not None:
                trace(prefill_out, next_logits, tuple(self._stop_token_ids), first_step_stop_prob)
''' + target))
p=Path('data_dev.py')
s=p.read_text().replace("for i,r in enumerate(read(ROOT/'bench.json')):","for i,r in enumerate(read(ROOT/'bench.json')):")
p.write_text(s.replace("    if clips:", "    if clips:").replace("            if i%8==rank:", "            if i%8==rank and (not order or i in order):").replace("clips=True,talks=True","clips=True,talks=True,order=None"))
p=Path('eos.py')
s=p.read_text()
s=s.replace('class Stream:',Path('audit.inc').read_text()+'\nclass Stream:')
s=s[:s.index('    def forward(self,kw):')]+Path('forward.inc').read_text()+s[s.index('    def draft_turn(self,**kw):'):]
s=s.replace("    groups={}\n    for split,i,offset,wav,uid in data(rank,mustc=True):","""    groups={}
    failed=[16,9,2,3,20,13,6,7][rank]
    stats=dict(n=0,maxima={},crossings=0,old_failures=0)
    from itertools import chain
    first=data(rank,talks=False,order={failed})
    rest=data(rank,mustc=True,order=set(range(40))-{failed})
    for split,i,offset,wav,uid in chain(first,rest):""")
s=s.replace("        stream=Stream(model,probe,groups)", """        stream=Stream(model,probe,groups)
        stream.audit_context=(out,stats,split,i,split=='clip' and i==failed)""")
s=s.replace("        print('EOS_OK'", """        if split=='clip' and i==failed:
            save(out/'gate.json',dict(clip=i,**stats))
            print('FIRST_CASE_PASS',i,stats,flush=True)
        print('EOS_OK'""")
s+="    save(out/'probability.json',stats)\n"
p.write_text(s)
