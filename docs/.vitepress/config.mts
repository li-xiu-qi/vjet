import { defineConfig } from 'vitepress'

const base = process.env.VITEPRESS_BASE || '/'

export default defineConfig({
  base,
  title: 'VJet',
  description: 'Light as a library. Fast as vLLM. Built only for vectors.',
  cleanUrls: true,
  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: `${base}logo.svg` }],
  ],
  themeConfig: {
    logo: '/logo.svg',
    siteTitle: 'VJet',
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
    search: { provider: 'local' },
    socialLinks: [{ icon: 'github', link: 'https://github.com/li-xiu-qi/vjet' }],
    footer: {
      message: 'Released under the Apache-2.0 License.',
      copyright: 'Copyright © 2026 li-xiu-qi',
    },
  },
})
