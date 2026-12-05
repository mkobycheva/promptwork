"""Shared loader plumbing without weights or downloads."""
import sys
from types import SimpleNamespace

import pytest
from promptwork import models


@pytest.mark.parametrize('dtype',['float32','float16','bfloat16'])
def test_one_offline_loader_dtype_seed_and_device(monkeypatch,tmp_path,dtype):
    calls={}
    class Model:
        def to(self,**kw):calls['to']=kw;return self
        def eval(self):calls['eval']=True;return self
    model=Model();tok=object()
    def tokenizer(path,**kw):calls['tok']=(path,kw);return tok
    def weights(path,**kw):calls['weights']=(path,kw);return model
    torch=SimpleNamespace(float32='fp32',float16='fp16',bfloat16='bf16',
        manual_seed=lambda seed:calls.update(seed=seed),
        cuda=SimpleNamespace(is_available=lambda:False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda:False)))
    monkeypatch.setitem(sys.modules,'torch',torch)
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=weights)))
    loaded=models.load_language_model(tmp_path,device='cpu',dtype=dtype,seed=9)
    assert loaded==(model,tok) and calls['seed']==9 and calls['eval']
    assert calls['to']=={'device':'cpu','dtype':getattr(torch,dtype)}
    assert calls['tok'][1]=={'local_files_only':True,'use_fast':True}
    assert calls['weights'][1]=={'local_files_only':True,'torch_dtype':getattr(torch,dtype)}
    assert models.cached_snapshot(str(tmp_path),None)==str(tmp_path.resolve())


def test_standalone_shared_backend_uses_the_common_loader(monkeypatch,tmp_path):
    from promptwork.token_scoring import HFBackend
    calls=[]
    model=SimpleNamespace(parameters=lambda:iter([SimpleNamespace(device='cpu')]),
                          config=SimpleNamespace(max_position_embeddings=4096))
    tokenizer=SimpleNamespace(chat_template='synthetic',model_max_length=8192)
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace())
    def loaded(path,**kwargs):calls.append((path,kwargs));return model,tokenizer
    monkeypatch.setattr(models,'load_language_model',loaded)
    backend=HFBackend(str(tmp_path),device='cpu',dtype='float16',seed=9)
    assert calls==[(str(tmp_path),{'device':'cpu','seed':9,'dtype':'float16'})]
    assert backend.model is model and backend.tokenizer is tokenizer
    assert backend.max_sequence_tokens==4096
