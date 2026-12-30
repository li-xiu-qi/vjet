import { defineConfig } from 'vitepress'

const base = process.env.VITEPRESS_BASE || '/'

export default defineConfig({
  base,
  title: 'VJet',
  cleanUrls: true,
  markdown: {
    math: true,
  },
  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: `${base}logo.svg` }],
  ],
  locales: {
    root: {
      label: 'English',
      lang: 'en-US',
      description: 'The high-performance inference engine for embeddings and reranking.',
      themeConfig: {
        nav: [
          { text: 'Quickstart', link: '/quickstart' },
          { text: 'Tutorials', link: '/tutorials' },
          { text: 'Guides', link: '/guides' },
          { text: 'Reference', link: '/reference' },
          { text: 'Benchmarks', link: '/benchmarks' },
          { text: 'GitHub', link: 'https://github.com/li-xiu-qi/vjet' },
        ],
        sidebar: [
          {
            text: 'Getting Started',
            items: [
              { text: 'Overview', link: '/' },
              { text: 'Quickstart & CLI', link: '/quickstart' },
              { text: 'Hands-On Tutorials', link: '/tutorials' },
              { text: 'Model Coverage', link: '/models' },
            ],
          },
          {
            text: 'Vector Search Course',
            items: [
              { text: '1. Vector Search Basics', link: '/vector-search-basics' },
              { text: '2. Dense & Sparse Embeddings', link: '/embeddings' },
              { text: '3. Text Chunking', link: '/chunking' },
              { text: '4. ColBERT Multi-Vector', link: '/colbert' },
              { text: '5. Reranking', link: '/reranking' },
              { text: '6. Multimodal Retrieval', link: '/multimodal' },
              { text: '7. Compression & Quantization', link: '/compression' },
              { text: '8. Retrieval Evaluation', link: '/evaluation' },
              { text: '9. Building RAG with VJet', link: '/rag' },
            ],
          },
          {
            text: 'Serving & Operations',
            items: [
              { text: 'HTTP API', link: '/http-api' },
              { text: 'Deployment & Tuning', link: '/deployment' },
              { text: 'Extending & Agent Skills', link: '/guides' },
            ],
          },
          {
            text: 'Reference & Internals',
            items: [
              { text: 'API & CLI Reference', link: '/reference' },
              { text: 'Architecture', link: '/architecture' },
              { text: 'Benchmarks', link: '/benchmarks' },
            ],
          },
        ],
        outline: { level: [2, 3] },
        footer: {
          message: 'Released under the Apache-2.0 License.',
          copyright: 'Copyright © 2026 li-xiu-qi',
        },
      },
    },
    zh: {
      label: '简体中文',
      lang: 'zh-CN',
      link: '/zh/',
      description: '专为向量嵌入与重排序打造的高性能推理引擎。',
      themeConfig: {
        nav: [
          { text: '快速上手', link: '/zh/quickstart' },
          { text: '实战教程', link: '/zh/tutorials' },
          { text: '进阶用法', link: '/zh/guides' },
          { text: '参数速查', link: '/zh/reference' },
          { text: '基准测试', link: '/zh/benchmarks' },
          { text: 'GitHub', link: 'https://github.com/li-xiu-qi/vjet' },
        ],
        sidebar: [
          {
            text: '快速入门',
            items: [
              { text: '概览', link: '/zh/' },
              { text: '快速上手与 CLI', link: '/zh/quickstart' },
              { text: '实战教程', link: '/zh/tutorials' },
              { text: '模型支持矩阵', link: '/zh/models' },
            ],
          },
          {
            text: '向量搜索体系课',
            items: [
              { text: '1. 向量搜索与语义检索基础', link: '/zh/vector-search-basics' },
              { text: '2. 稠密与稀疏向量推理', link: '/zh/embeddings' },
              { text: '3. 文本分块与入库前处理', link: '/zh/chunking' },
              { text: '4. ColBERT 多向量推理', link: '/zh/colbert' },
              { text: '5. 文档重排推理', link: '/zh/reranking' },
              { text: '6. 跨模态与视觉文档检索', link: '/zh/multimodal' },
              { text: '7. 向量压缩与量化漏斗', link: '/zh/compression' },
              { text: '8. 检索系统离线评测', link: '/zh/evaluation' },
              { text: '9. 基于 VJet 组合构建 RAG', link: '/zh/rag' },
            ],
          },
          {
            text: '服务与运维',
            items: [
              { text: 'HTTP API', link: '/zh/http-api' },
              { text: '部署、调优与排障', link: '/zh/deployment' },
              { text: '自定义扩展与 Agent Skills', link: '/zh/guides' },
            ],
          },
          {
            text: '参考与原理',
            items: [
              { text: 'API 与 CLI 参数速查', link: '/zh/reference' },
              { text: '架构设计', link: '/zh/architecture' },
              { text: '基准实测', link: '/zh/benchmarks' },
            ],
          },
        ],
        outline: { level: [2, 3], label: '本页目录' },
        docFooter: { prev: '上一页', next: '下一页' },
        returnToTopLabel: '返回顶部',
        sidebarMenuLabel: '菜单',
        darkModeSwitchLabel: '外观',
        langMenuLabel: '切换语言',
        footer: {
          message: '基于 Apache-2.0 许可证发布。',
          copyright: 'Copyright © 2026 li-xiu-qi',
        },
      },
    },
  },
  themeConfig: {
    logo: '/logo.svg',
    siteTitle: 'VJet',
    search: {
      provider: 'local',
      options: {
        locales: {
          zh: {
            translations: {
              button: {
                buttonText: '搜索文档',
                buttonAriaLabel: '搜索文档',
              },
              modal: {
                noResultsText: '无法找到相关结果',
                resetButtonTitle: '清除查询条件',
                footer: {
                  selectText: '选择',
                  navigateText: '切换',
                  closeText: '关闭',
                },
              },
            },
          },
        },
      },
    },
    socialLinks: [{ icon: 'github', link: 'https://github.com/li-xiu-qi/vjet' }],
  },
})
