"""masa_sunucu.py - Arazi örtüsü inceleme masası (sadece Python standart kütüphanesi).

Ulukent projesindeki inceleme sunucusunun (izdusum/kodlar/inceleme_sunucu.py) sadeleştirilmiş hali.

  GET  /           -> masa/masa.html
  GET  /kayit      -> masa/kararlar.json (yoksa {})
  POST /karar      -> {"id", "karar": model|wc|sinif|emin_degil|hicbiri|not|"", "sinif": int|null, "not": str (isteğe bağlı)}
                      karar "" ise kayıt silinir (geri al).

Her tuşta diske yazılır; sayfa kapansa da kaybolmaz.
Kullanım: python masa_sunucu.py  ->  http://localhost:8766
"""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json, threading, time

import sys
# İsteğe bağlı: python masa_sunucu.py <klasör> <port>  (hakem masası: hakem 8768)
MASA = Path(__file__).resolve().parents[1] / (sys.argv[1] if len(sys.argv) > 1 else "masa")
KAYIT = MASA / "kararlar.json"
KILIT = threading.Lock()
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8766


def oku():
    return json.loads(KAYIT.read_text(encoding="utf-8")) if KAYIT.exists() else {}


class Isleyici(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(MASA), **k)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, veri, kod=200):
        b = json.dumps(veri, ensure_ascii=False).encode("utf-8")
        self.send_response(kod)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            ana = "hakem.html" if (MASA / "hakem.html").exists() else "masa.html"
            self.send_response(302); self.send_header("Location", "/" + ana); self.end_headers(); return
        if self.path.startswith("/kayit"):
            with KILIT:
                return self._json(oku())
        return super().do_GET()

    def do_POST(self):
        if self.path != "/karar":
            return self._json({"hata": "yok"}, 404)
        veri = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with KILIT:
            k = oku()
            if veri.get("karar"):
                k[veri["id"]] = {"karar": veri["karar"], "sinif": veri.get("sinif"), "zaman": round(time.time())}
                if veri.get("not"):          # kullanıcının gözlem notu (karar "not" ise sınıfı Claude önerir, kullanıcı onaylar)
                    k[veri["id"]]["not"] = veri["not"]
            else:
                k.pop(veri["id"], None)
            KAYIT.write_text(json.dumps(k, ensure_ascii=False, indent=1), encoding="utf-8")
        self._json({"tamam": True, "sayi": len(k)})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"İnceleme masası: http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Isleyici).serve_forever()
