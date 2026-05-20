const fs = require("fs");
const path = require("path");
const sharp = require("sharp");
const pngToIcoModule = require("png-to-ico");
const pngToIco = pngToIcoModule.default || pngToIcoModule;

const root = path.join(__dirname, "..");
const svgPath = path.join(root, "build", "icon.svg");
const pngPath = path.join(root, "build", "icon.png");
const icoPath = path.join(root, "build", "icon.ico");

async function main() {
  await sharp(svgPath)
    .resize(256, 256)
    .png()
    .toFile(pngPath);

  const icoBuffer = await pngToIco(pngPath);
  fs.writeFileSync(icoPath, icoBuffer);

  console.log("Created:", icoPath);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});