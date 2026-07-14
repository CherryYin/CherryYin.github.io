# Cherry's Knowledge

基于 **Hugo + PaperMod** 的个人知识博客，通过 GitHub Pages 自动部署。

- 站点地址：<https://CherryYin.github.io/>
- 主题：[PaperMod](https://github.com/adityatelange/hugo-PaperMod)

## 本地预览

```bash
# 安装 Hugo extended（>= 0.146.0）
hugo server -D  # -D 包含草稿
```

浏览器打开 <http://localhost:1313>。

## 写作

```bash
hugo new content/posts/my-post.md
```

编辑 `content/posts/` 下的 Markdown 文件，把 `draft` 改为 `false`，提交到 `main` 分支即可自动发布。

## 目录结构

```
content/posts/   文章
archetypes/      新建文章模板
hugo.toml        站点配置
themes/PaperMod  主题（git submodule）
.github/workflows/hugo.yml  自动部署工作流
```

## 部署

推送到 `main` 分支后，GitHub Actions 自动构建并发布到 GitHub Pages。
首次使用前需在仓库 **Settings → Pages → Source** 选择 **GitHub Actions**。
