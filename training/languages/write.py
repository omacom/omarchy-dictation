"""write.py <seconds> [language...]: Qwen4 writes clean dictation in 13 languages, some with a {wrong|right} phrase -> gen/<language>.jsonl"""
import json,random,sys,time,urllib.request,threading,re,os
T=time.time()+float(sys.argv[1]);random.seed(time.time());os.makedirs("gen",exist_ok=True);LOCK=threading.Lock();N={};ERR=[]
from languages import LANG
WHO=["a software developer","a nurse","a restaurant owner","a teacher","a lawyer","a parent planning the week","a student","a sales manager","a plumber","a journalist","a designer","an accountant","a farmer","a researcher","a landlord","a musician","a system administrator","a volunteer","a travel agent","a retiree","a recruiter","a photographer","a pharmacist","a small-shop owner"]
WHAT=["work chat messages","emails","notes to self","to-do lists","instructions to an AI assistant","bug reports and code comments","text messages to family","meeting notes","a longer thoughtful paragraph (3 to 5 sentences)","calendar requests","questions to a colleague","product feedback","a story about the day","shopping and errands","document paragraphs"]
KIND={"swap":(48,"Fluent, correct sentences. In each, take ONE phrase (a day, time, number, amount, name, place, thing, person, colour, verb or longer part of the sentence) and write it as {{wrong|right}}: first a similar phrase the speaker might say by mistake, then the right one. Both must fit the sentence grammatically exactly as they stand, with their own article, preposition or ending inside the braces. Example of the form in English: We meet {{on Tuesday|on Wednesday}} at noon. Vary what is swapped and where in the sentence it stands."),
"keep":(24,"Fluent, correct sentences that use words such as: {words}, each with its REAL meaning in the sentence, or that contrast, repeat or list things on purpose (two days, two names, a word repeated for emphasis). Nothing was said by mistake and there are no hesitation sounds."),
"plain":(20,"Fluent dictation without any mistake, hesitation or change of mind."),
"late":(8,"The speaker says something, and one or two sentences LATER changes a detail of it in a way that could only be fixed by rewriting the earlier sentence. Two to four sentences, said naturally, no hesitation sounds.")}
def one(l):
    name,um,soft,cue,_=LANG[l];k=random.choices(list(KIND),[v[0] for v in KIND.values()])[0]
    long=k=="late"
    p=f"""Write 12 different things that {random.choice(WHO)} dictates to a computer in {name}: {random.choice(WHAT)}. Write the way a speech recognizer would, in {name} only, with normal punctuation and spelling.
{KIND[k][1].format(words=", ".join(random.sample(soft+cue,min(5,len(soft+cue)))))}
Everything natural for a native speaker, not translated from English. Vary length from {"20 to 70" if long else "3 to 30"} words, vary names, places and topics. No two alike. Answer with exactly 12 lines, one item per line, no numbers, no headings, no quotes. Seed {random.randrange(10**6)}."""
    r=urllib.request.Request("http://127.0.0.1:18300/v1/chat/completions",data=json.dumps({"messages":[{"role":"user","content":p}],"temperature":.8,"top_p":.95,"max_tokens":2200,"chat_template_kwargs":{"enable_thinking":False}}).encode(),headers={"Content-Type":"application/json"})
    try: c=json.load(urllib.request.urlopen(r,timeout=240))["choices"][0];A=[re.sub(r"^\s*(?:\d+[.)]|[-*•])\s+","",x).strip() for x in c["message"]["content"].split("\n") if x.strip()][:12-(c["finish_reason"]!="stop")]
    except Exception as e: ERR.append(str(e)[:90]);return
    with LOCK:
        open(f"gen/{l}.jsonl","a").writelines(json.dumps(dict(kind=k,t=a),ensure_ascii=False)+"\n" for a in A);N[l]=N.get(l,0)+len(A)
def loop():
    while time.time()<T:
        with LOCK: l=min(sys.argv[2:] or list(LANG)[1:],key=lambda l:(N.get(l,0)+PEND.get(l,0),random.random()));PEND[l]=PEND.get(l,0)+12
        one(l)
        with LOCK: PEND[l]-=12
PEND={};W=[threading.Thread(target=loop) for _ in range(int(os.environ.get("SLOTS",12)))];[w.start() for w in W];[w.join() for w in W];print(N,len(ERR),ERR[:3])
