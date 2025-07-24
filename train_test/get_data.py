import pandas as pd
from app.utils.database import kingbase_connection
from datetime import datetime
import os

def export_well_info_to_excel(output_dir="exports"):
    """
    从数据库读取well_info表数据并保存为本地Excel文件

    参数:
        output_dir: 保存Excel文件的目录路径，默认为"exports"
    """
    try:
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)

        # 连接数据库
        conn = kingbase_connection()
        cursor = conn.cursor()

        # 查询well_info表数据
        cursor.execute("SELECT * FROM well_info")
        rows = cursor.fetchall()
        column_names = [desc[0] for desc in cursor.description]

        # 转换为DataFrame
        df = pd.DataFrame(rows, columns=column_names)

        # 生成带有时间戳的文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"well_info_export_{timestamp}.xlsx"
        filepath = os.path.join(output_dir, filename)

        # 保存为Excel文件
        df.to_excel(filepath, index=False, sheet_name='Well Info')

        print(f"数据已成功导出到: {filepath}")
        return filepath

    except Exception as e:
        print(f"导出失败: {str(e)}")
        raise
    finally:
        if 'cursor' in locals():
            cursor.close()
        if 'conn' in locals():
            conn.close()







# 使用示例
if __name__ == "__main__":
    # 然后处理数据
    exported_file = export_well_info_to_excel()
