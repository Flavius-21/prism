"""Web 界面包

只有两个文件：
  app.py   FastAPI 应用（路由、流、API）
  page.py  页面的 HTML/CSS/JS，全部内联在一个字符串里

不拆静态文件目录：只有一个页面，拆开只会多出一堆路径要维护，
而且 Frozen 到 exe 时静态目录的定位是个经典坑。
"""
