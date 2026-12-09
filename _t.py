import io,re
s=io.open("code/cellgemma_qa/prompt.py",encoding="utf-8").read()
i=s.index("def build_drug_text")
print(s[i:i+900])
