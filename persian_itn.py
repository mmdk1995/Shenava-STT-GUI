# Persian inverse text normalization (spoken -> digits) for Shenava ASR output.
# The models spell numbers on purpose; this converts them back at inference time.
import re

U={"صفر":0,"یک":1,"دو":2,"سه":3,"چهار":4,"پنج":5,"شش":6,"شیش":6,"هفت":7,"هشت":8,"نه":9}
T={"ده":10,"یازده":11,"دوازده":12,"سیزده":13,"چهارده":14,"پانزده":15,"پونزده":15,"شانزده":16,"شونزده":16,"هفده":17,"هیفده":17,"هجده":18,"هیجده":18,"نوزده":19}
TY={"بیست":20,"سی":30,"چهل":40,"پنجاه":50,"شصت":60,"هفتاد":70,"هشتاد":80,"نود":90}
H={"صد":100,"یکصد":100,"دویست":200,"سیصد":300,"چهارصد":400,"پانصد":500,"پونصد":500,"ششصد":600,"شیشصد":600,"هفتصد":700,"هشتصد":800,"نهصد":900}
S={"هزار":1000,"میلیون":1000000,"میلیارد":1000000000}
NUM=set(U)|set(T)|set(TY)|set(H)|set(S)
_FA="۰۱۲۳۴۵۶۷۸۹"

def _val(w):
    for d in (U,T,TY,H):
        if w in d: return d[w]
    return None

def _group(w):
    # Which place-value category a number word belongs to, used to decide
    # whether a "و" ("and") between two number words is a grammatically
    # valid continuation of the SAME number, or the start of a new one.
    if w in U: return "U"
    if w in T: return "T"
    if w in TY: return "TY"
    if w in H: return "H"
    if w in S: return "S"
    return None

def _to_digits(n, persian_digits, min_width=1):
    s = str(n).rjust(min_width, "0")
    if persian_digits:
        s = "".join(_FA[int(c)] for c in s)
    return s

def _to_int(digit_str):
    # digit_str may already be Latin or Persian digits (itn() renders
    # numbers before the time-pattern pass runs).
    table = str.maketrans(_FA, "0123456789")
    return int(digit_str.translate(table))

# Collapses "<hour> و <minute> دقیقه" (e.g. "ده و سی دقیقه") into an "H:MM"
# clock time, only when both numbers are already-valid hour/minute values.
# Runs after the main word->digit merge below, so it matches digit strings
# (Latin or Persian) rather than the original spelled-out words.
_TIME_PATTERN = re.compile(r"([0-9\u06f0-\u06f9]+)\s+و\s+([0-9\u06f0-\u06f9]+)\s+دقیقه")

def _collapse_time_patterns(text, persian_digits):
    def _replace(m):
        hour = _to_int(m.group(1))
        minute = _to_int(m.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return f"{_to_digits(hour, persian_digits)}:{_to_digits(minute, persian_digits, min_width=2)}"
        return m.group(0)
    return _TIME_PATTERN.sub(_replace, text)

def itn(text, persian_digits=True):
    ws=text.split(); out=[]; i=0
    while i<len(ws):
        if ws[i] in NUM:
            total=0; cur=0; j=i; last_group=None
            while j<len(ws):
                w=ws[j]
                if w=="و":
                    # Only fold this "and" into the same number if the
                    # transition is grammatically valid Persian composition:
                    #   - anything can start the remainder right after a
                    #     scale word (e.g. "هزار و سیصد" = 1300)
                    #   - hundred -> teen/ten/unit (سیصد و دوازده = 312)
                    #   - ten -> unit (بیست و دو = 22)
                    # Teens and units never combine further via "و" - e.g.
                    # "ده و سی" is NOT the number 40 (it's two separate
                    # numbers, as in a spoken time "ten and thirty").
                    if j+1<len(ws) and ws[j+1] in NUM:
                        nxt=_group(ws[j+1])
                        allowed = (
                            nxt=="S"
                            or last_group is None
                            or (last_group=="H" and nxt in ("T","TY","U"))
                            or (last_group=="TY" and nxt=="U")
                        )
                        if allowed:
                            j+=1; continue
                    break
                elif w in NUM:
                    grp=_group(w)
                    if grp=="S":
                        total+=(cur if cur else 1)*S[w]; cur=0
                        last_group=None  # remainder after a scale word starts fresh
                    else:
                        cur+=_val(w) or 0
                        last_group=grp
                    j+=1
                else:
                    break
            total+=cur
            s=str(total)
            if persian_digits: s="".join(_FA[int(c)] for c in s)
            out.append(s); i=j
        else:
            out.append(ws[i]); i+=1
    result=" ".join(out)
    return _collapse_time_patterns(result, persian_digits)