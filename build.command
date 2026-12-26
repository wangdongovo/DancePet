#!/bin/zsh
set -eu
cd "${0:A:h}"
export MACOSX_DEPLOYMENT_TARGET=26.0
version=$(plutil -extract version raw -o - package.json)
build=$(plutil -extract buildNumber raw -o - package.json)
app=DancePet.app/Contents
ort=onnxruntime-osx-arm64-1.23.2
mkdir -p $app/{MacOS,Resources,Frameworks}
clang++ -arch arm64 -O3 -std=c++17 -I$ort/include -c Infer.cpp -o Infer.o
clang++ -arch arm64 -O3 -std=c++17 -c Polish.cpp -o Polish.o
clang++ -arch arm64 -O3 -std=c++17 -I$ort/include -c Automatic.cpp -o Automatic.o
swiftc -target arm64-apple-macosx26.0 -O -swift-version 5 -parse-as-library -lz -lc++ -L$ort/lib -lonnxruntime -Xlinker -rpath -Xlinker @executable_path/../Frameworks DancePet.swift Infer.o Polish.o Automatic.o -o $app/MacOS/DancePet
cp $ort/lib/libonnxruntime.1.23.2.dylib $app/Frameworks/
codesign -f -s - $app/Frameworks/libonnxruntime.1.23.2.dylib
cp -R models Notices $app/Resources/
cp DancePet.icns DancePetMenu*.png RVM.mlmodel LICENSE $app/Resources/
cat > $app/Info.plist <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>LSMinimumSystemVersion</key><string>26.0</string>
<key>CFBundleName</key><string>DancePet</string>
<key>CFBundleDisplayName</key><string>DancePet</string>
<key>CFBundleIconFile</key><string>DancePet.icns</string>
<key>LSUIElement</key><true/>
<key>CFBundleExecutable</key><string>DancePet</string>
<key>CFBundleIdentifier</key><string>local.dw.DancePet</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>$build</string>
<key>CFBundleShortVersionString</key><string>$version</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
codesign --force --sign - DancePet.app
