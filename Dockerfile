# 指定环境
FROM python:3.9-slim

# 工作路径不设置就是默认的
WORKDIR /app

# 把项目全部复制到工作路径下
COPY . /app

# 这个是在网上下载，需要联网
RUN pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/


# 暴露的端口号
EXPOSE 5000

CMD ["flask", "run", "--host=0.0.0.0", "--port=5000"]