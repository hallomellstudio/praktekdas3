Jalankan di terminal:
#1
python -m pip install -r requirements.txt
python analyst.py

#2
ollama list
python analyst.py --model "qwen2.5:1.5b"



Jika excel ada di lokasi lain: 
python analyst.py --excel "C:\lokasi\data.xlsx"



#3 Tambahkan antarmuka streamlit
Jalankan:
python -m streamlit run analyst.py

python -m pip install -r requirements.txt
python -m streamlit run analyst.py
