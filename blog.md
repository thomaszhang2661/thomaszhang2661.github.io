---
layout: default
title: Blog
permalink: /blog/
alt_url: /zh/blog/
---
<div class="home">
  <h1 class="page-heading">Blog</h1>
  <p>Notes on LLM inference, KV-cache quantization and GPU kernels. <a href="{{ '/feed.xml' | relative_url }}">RSS</a></p>
  <h2>LLM inference</h2>
  {% include post-list.html excerpt=true section="main" %}
  <h2>Other topics: optimization and computational physics</h2>
  {% include post-list.html excerpt=true section="side" %}
</div>
