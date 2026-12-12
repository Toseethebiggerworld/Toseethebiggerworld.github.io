const fs = require('node:fs');
const path = require('node:path');

hexo.extend.generator.register('post-sibling-assets', function (locals) {
  const postsDirectory = path.resolve(hexo.base_dir, hexo.config.source_dir, '_posts');
  const generatedAssets = [];

  for (const post of locals.posts.toArray()) {
    const postDirectory = path.dirname(post.full_source);
    const relativeDirectory = path.relative(postsDirectory, postDirectory);

    if (!relativeDirectory || relativeDirectory.startsWith('..') || path.isAbsolute(relativeDirectory)) {
      continue;
    }

    for (const entry of fs.readdirSync(postDirectory, { withFileTypes: true })) {
      if (!entry.isFile() || /\.(md|markdown)$/i.test(entry.name)) continue;

      const assetPath = path.join(postDirectory, entry.name);
      const postOutputDirectory = post.path.replace(/\\/g, '/').replace(/index\.html$/, '');
      generatedAssets.push({
        path: path.posix.join(postOutputDirectory, entry.name),
        data: () => fs.createReadStream(assetPath)
      });
    }
  }

  return generatedAssets;
});
