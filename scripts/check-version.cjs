const {execFileSync} = require('node:child_process');
const git = (...args) => execFileSync('git', args, {encoding: 'utf8'}).trim();
const {version, buildNumber} = require('../package.json');
const stable = /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/;
if (!stable.test(version) || !Number.isSafeInteger(buildNumber) || buildNumber < 1)
  throw Error('Expected a stable X.Y.Z version and a positive integer buildNumber');
const tag = git('tag', '--list', 'v*', '--sort=-version:refname')
  .split('\n').find(t => stable.test(t.slice(1)));
if (tag) {
  const previous = tag.slice(1).split('.').map(Number);
  const change = version.split('.').map((v,i) => Number(v)-previous[i]).find(Boolean) || 0;
  if (change < 0) throw Error('Version is older than ' + tag);
  const lastBuild = JSON.parse(git('show', tag + ':package.json')).buildNumber;
  if (change ? buildNumber <= lastBuild : buildNumber !== lastBuild)
    throw Error('Increment buildNumber only with a new release, previous build ' + lastBuild);
}
console.log('release=' + (tag !== 'v' + version));
