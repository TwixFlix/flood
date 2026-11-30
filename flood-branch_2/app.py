import os
import subprocess
# 新增 request 模組以接收前端傳來的 JSON 資料
from flask import Flask, render_template, jsonify, send_from_directory, request

app = Flask(__name__)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/run_simulation', methods=['POST'])
def run_simulation():
    try:
        # 接收前端傳來的 JSON 資料
        data = request.get_json()
        target_date = data.get('date') if data else None

        if not target_date:
            return jsonify({"status": "error", "message": "請提供預測日期！"})

        # 在此設定您實際呼叫模擬專案的指令
        # 這裡將前端選取的 target_date (如 '2026-12-01') 傳入您的參數中
        # cmd = ["python", "run_area.py", "--data", "taipei_lon_data", "--date", target_date]
        # subprocess.run(cmd, check=True)

        return jsonify({
            "status": "success",
            "message": f"模擬執行完成！預測日期：{target_date}",
            "image_url": "/results/hazard_map.png"
        })
    except subprocess.CalledProcessError as e:
        return jsonify({"status": "error", "message": f"執行失敗，錯誤碼: {e.returncode}"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


@app.route('/results/<path:filename>')
def get_results(filename):
    return send_from_directory('flood_results', filename)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port)