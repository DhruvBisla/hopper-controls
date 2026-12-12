# Hopper Flight Control

```sh
python3 -m pip install -r requirements.txt
python3 main.py
python3 controllability.py
```

`main.py` plans to first foot contact and animates a perturbed flight with TVLQR.
Physical parameters are in `dynamics.py`.
`controllability.py` compares three flight references.
