import { defineConfig } from 'vitepress'

const base = process.env.VITEPRESS_BASE || '/'

export default defineConfig({
  base,
  title: 'VJet',
  cleanUrls: true,
  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: `${base}logo.svg` }],
  ],
  locales: {
    root: {
      label: 'English',
      lang: 'en-US',
      description: 'Light as a library. Fast as vLLM. Built only for vectors.',
      themeConfig: {
        nav: [
          { text: 'Guide', link: '/quickstart' },
          { text: 'Models', link: '/models' },
          { text: 'HTTP API', link: '/http-api' },
          { text: 'Benchmarks', link: '/benchmarks' },
          { text: 'GitHub', link: 'https://github.com/li-xiu-qi/vjet' },
        ],
        sidebar: [
          {
            text: 'Guide',
            items: [
              { text: 'Overview', link: '/' },
              { text: 'Quickstart & CLI', link: '/quickstart' },
              { text: 'Model Coverage', link: '/models' },
              { text: 'HTTP API', link: '/http-api' },
            ],
          },
          {
            text: 'Internals & Evidence',
            items: [
              { text: 'Architecture', link: '/architecture' },
              { text: 'Benchmarks', link: '/benchmarks' },
            ],
          },
        ],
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
      description: '像普通 Python 库一样轻，跑出推理引擎的速度。',
      themeConfig: {
        nav: [
          { text: '指南', link: '/zh/quickstart' },
          { text: '模型', link: '/zh/models' },
          { text: 'HTTP API', link: '/zh/http-api' },
          { text: '基准测试', link: '/zh/benchmarks' },
          { text: 'GitHub', link: 'https://github.com/li-xiu-qi/vjet' },
        ],
        sidebar: [
          {
            text: '使用指南',
            items: [
              { text: '概览', link: '/zh/' },
              { text: '快速上手与 CLI', link: '/zh/quickstart' },
              { text: '模型支持矩阵', link: '/zh/models' },
              { text: 'HTTP API', link: '/zh/http-api' },
            ],
          },
          {
            text: '架构与基准',
            items: [
              { text: '架构设计', link: '/zh/architecture' },
              { text: '基准实测', link: '/zh/benchmarks' },
            ],
          },
        ],
        outline: { label: '本页目录' },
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
