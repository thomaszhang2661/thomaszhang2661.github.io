---
layout: default
title: 博客
lang: zh-CN
permalink: /zh/blog/
alt_url: /blog/
---
<div class="home">
  <h1 class="page-heading">博客</h1>
  <p>关于大模型推理、KV cache 量化和 GPU 内核的笔记。<a href="{{ '/feed.xml' | relative_url }}">RSS</a></p>
  <h2>大模型推理</h2>
  {% include post-list.html excerpt=true section="main" %}
  <h2>其他：优化与计算物理</h2>
  {% include post-list.html excerpt=true section="side" %}
</div>
